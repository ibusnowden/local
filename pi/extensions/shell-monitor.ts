/**
 * shell-monitor.ts — Shell monitoring for pi.
 *
 * Tracks every shell command the agent runs (the `bash` tool) and every
 * `!`/`!!` command the user runs, records timing, exit status, and a short
 * output snippet, persists the log to disk, and surfaces it via commands and
 * a tool.
 *
 * Commands:
 *   /shell [N]           Show the last N shell commands from this session (default 15)
 *   /shell all [N]       Show the last N shell commands from the persisted log (all sessions)
 *   /shell clear         Clear the in-memory session history
 *   /shell running       Show currently-running shell commands
 *   /shell help          Show help
 *   /shells              Alias for /shell
 *
 * Tool:
 *   shell_monitor        Returns recent shell commands as structured data for the agent
 *
 * While a command is running, a status widget shows it above the editor.
 */
import type {
	ExtensionAPI,
	ExtensionContext,
	ToolCallEvent,
	ToolExecutionStartEvent,
	ToolResultEvent,
	UserBashEvent,
} from "@earendil-works/pi-coding-agent";
import { isToolCallEventType, isBashToolResult } from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const MESSAGE_TYPE = "shell-monitor";
const HISTORY_LIMIT = 200;

interface ShellEntry {
	id: number;
	source: "agent" | "user";
	command: string;
	cwd: string;
	startedAt: number;
	endedAt?: number;
	durationMs?: number;
	isError?: boolean;
	exitCode?: number | null;
	snippet?: string;
}

interface RunningCmd {
	command: string;
	startedAt: number;
}

/* -------------------------------------------------------------------------- */
/* Config dir + log file                                                       */
/* -------------------------------------------------------------------------- */

function configDir(): string {
	return process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".pi", "agent");
}

function logFile(): string {
	return path.join(configDir(), "shell-monitor.jsonl");
}

function appendToLog(entry: ShellEntry): void {
	const line = JSON.stringify(entry) + "\n";
	// Fire-and-forget; monitoring data is best-effort.
	fs.promises.appendFile(logFile(), line, { encoding: "utf-8" }).catch(() => {
		// ignore write errors
	});
}

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */

let nextId = 1;

function truncate(text: string, max: number): string {
	const single = text.replace(/\s+/g, " ").trim();
	if (single.length <= max) return single;
	return single.slice(0, max) + "…";
}

function formatDuration(ms: number): string {
	if (ms < 1000) return `${ms}ms`;
	if (ms < 60_000) return `${(ms / 1000).toFixed(1)}s`;
	const m = Math.floor(ms / 60_000);
	const s = Math.round((ms % 60_000) / 1000);
	return `${m}m${s}s`;
}

function formatTime(ts: number): string {
	const d = new Date(ts);
	return d.toLocaleTimeString(undefined, { hour12: false });
}

function parseExitCode(text: string): number | null {
	const m1 = text.match(/exited with code (-?\d+)/i);
	if (m1) return Number.parseInt(m1[1], 10);
	const m2 = text.match(/exit code (-?\d+)/i);
	if (m2) return Number.parseInt(m2[1], 10);
	return null;
}

function extractText(content: unknown): string {
	if (!Array.isArray(content)) return "";
	return content
		.filter((c): c is { type: "text"; text: string } => !!c && typeof c === "object" && c.type === "text")
		.map((c) => c.text)
		.join("\n");
}

function entryLine(e: ShellEntry, width: number): string {
	const status = e.source === "user" ? "!" : "$";
	const dur = e.durationMs != null ? formatDuration(e.durationMs) : "—";
	const code = e.exitCode != null ? (e.exitCode === 0 ? "✓" : `✗${e.exitCode}`) : e.isError ? "✗" : "?";
	const time = formatTime(e.startedAt);
	const cmd = truncate(e.command, Math.max(20, width - 40));
	return `${status} ${code} ${dur.padStart(7)} ${time}  ${cmd}`;
}

/* -------------------------------------------------------------------------- */
/* Extension                                                                   */
/* -------------------------------------------------------------------------- */

export default function shellMonitorExtension(pi: ExtensionAPI): void {
	const history: ShellEntry[] = [];
	const pending = new Map<string, { command: string; startedAt: number }>();
	const running = new Map<string, RunningCmd>();

	function updateWidget(ctx: ExtensionContext): void {
		if (running.size === 0) {
			ctx.ui.setStatus("shell-monitor", undefined);
			ctx.ui.setWidget("shell-monitor", undefined);
			return;
		}
		const lines: string[] = ["⚡ Running shell commands:"];
		for (const [id, cmd] of running) {
			const elapsed = formatDuration(Date.now() - cmd.startedAt);
			lines.push(`  ${truncate(cmd.command, 70)} (${elapsed})`);
		}
		ctx.ui.setStatus("shell-monitor", `⚡ ${running.size} shell command${running.size === 1 ? "" : "s"} running`);
		ctx.ui.setWidget("shell-monitor", lines);
	}

	function record(entry: ShellEntry): void {
		history.push(entry);
		if (history.length > HISTORY_LIMIT) history.splice(0, history.length - HISTORY_LIMIT);
		appendToLog(entry);
	}

	/* ---- agent bash tool: stash command at tool_call (typed input) ---- */
	pi.on("tool_call", async (event: ToolCallEvent, _ctx: ExtensionContext) => {
		if (!isToolCallEventType("bash", event)) return;
		const command = event.input.command ?? "";
		// Cap pending to avoid unbounded growth from blocked tool calls.
		if (pending.size > 100) {
			const first = pending.keys().next().value;
			if (first) pending.delete(first);
		}
		pending.set(event.toolCallId, { command, startedAt: Date.now() });
	});

	/* ---- agent bash tool: mark running at execution start ---- */
	pi.on("tool_execution_start", async (event: ToolExecutionStartEvent, ctx: ExtensionContext) => {
		if (event.toolName !== "bash") return;
		const stashed = pending.get(event.toolCallId);
		const command = stashed?.command ?? (event.args && typeof event.args === "object" && "command" in event.args ? String((event.args as { command?: unknown }).command) : event.toolCallId);
		running.set(event.toolCallId, { command, startedAt: stashed?.startedAt ?? Date.now() });
		updateWidget(ctx);
	});

	/* ---- agent bash tool: finalize at tool_result ---- */
	pi.on("tool_result", async (event: ToolResultEvent, ctx: ExtensionContext) => {
		if (!isBashToolResult(event)) return;
		const stashed = pending.get(event.toolCallId);
		pending.delete(event.toolCallId);
		running.delete(event.toolCallId);
		updateWidget(ctx);
		if (!stashed) return;
		const text = extractText(event.content);
		const exitCode = parseExitCode(text);
		const snippet = truncate(text.split("\n").filter(Boolean).slice(-2).join(" | "), 200);
		record({
			id: nextId++,
			source: "agent",
			command: stashed.command,
			cwd: ctx.cwd,
			startedAt: stashed.startedAt,
			endedAt: Date.now(),
			durationMs: Date.now() - stashed.startedAt,
			isError: event.isError,
			exitCode: exitCode ?? (event.isError ? null : 0),
			snippet,
		});
	});

	/* ---- user ! / !! commands ---- */
	pi.on("user_bash", async (event: UserBashEvent, ctx: ExtensionContext) => {
		record({
			id: nextId++,
			source: "user",
			command: event.command,
			cwd: event.cwd,
			startedAt: Date.now(),
		});
		// Return undefined → let pi's default bash handling proceed.
		return undefined;
	});

	/* ---- /shell command ---- */
	pi.registerCommand("shell", {
		description: "Show recent shell commands (agent bash + user ! commands)",
		handler: async (args, ctx) => {
			const trimmed = (args ?? "").trim();
			const parts = trimmed.split(/\s+/).filter(Boolean);
			const sub = parts[0]?.toLowerCase();

			if (sub === "help" || sub === "?") {
				ctx.ui.notify(
					[
						"Shell monitor commands:",
						"  /shell [N]           Last N commands this session (default 15)",
						"  /shell all [N]       Last N commands from the persisted log (all sessions)",
						"  /shell clear         Clear in-memory session history",
						"  /shell running       Show currently-running commands",
						"  /shell help          Show this help",
					].join("\n"),
					"info",
				);
				return;
			}

			if (sub === "clear") {
				history.length = 0;
				ctx.ui.notify("Cleared in-memory shell history.", "info");
				return;
			}

			if (sub === "running") {
				if (running.size === 0) {
					ctx.ui.notify("No shell commands currently running.", "info");
					return;
				}
				const lines = ["Running shell commands:"];
				for (const [id, cmd] of running) {
					lines.push(`  ${truncate(cmd.command, 70)} (${formatDuration(Date.now() - cmd.startedAt)})`);
				}
				ctx.ui.notify(lines.join("\n"), "info");
				return;
			}

			if (sub === "all") {
				const n = Number.parseInt(parts[1] ?? "20", 10);
				const count = Number.isFinite(n) && n > 0 ? n : 20;
				let entries: ShellEntry[] = [];
				try {
					const raw = await fs.promises.readFile(logFile(), "utf-8");
					const lines = raw.split("\n").filter(Boolean);
					const parsed: ShellEntry[] = [];
					for (const line of lines) {
						try {
							parsed.push(JSON.parse(line) as ShellEntry);
						} catch {
							// skip malformed
						}
					}
					entries = parsed.slice(-count);
				} catch {
					ctx.ui.notify("No persisted shell log yet.", "info");
					return;
				}
				if (entries.length === 0) {
					ctx.ui.notify("No shell commands in the log.", "info");
					return;
				}
				ctx.ui.notify(formatEntries(entries, "Persisted shell log (last " + entries.length + ")"), "info");
				return;
			}

			// Default: show last N from in-memory history
			let n = Number.parseInt(parts[0] ?? "15", 10);
			if (!Number.isFinite(n) || n <= 0) n = 15;
			const entries = history.slice(-n);
			if (entries.length === 0) {
				ctx.ui.notify("No shell commands recorded this session yet.", "info");
				return;
			}
			ctx.ui.notify(formatEntries(entries, "Shell history (this session)"), "info");
		},
	});

	/* ---- /shells alias ---- */
	pi.registerCommand("shells", {
		description: "Alias for /shell (show recent shell commands)",
		handler: async (args, ctx) => {
			// Delegate by re-dispatching the same args.
			const shellCmd = pi.getCommands().find((c) => c.name === "shell");
			if (shellCmd) {
				// Re-implement inline to avoid command recursion complexity.
			}
			const trimmed = (args ?? "").trim();
			const parts = trimmed.split(/\s+/).filter(Boolean);
			const sub = parts[0]?.toLowerCase();
			if (sub === "running") {
				if (running.size === 0) {
					ctx.ui.notify("No shell commands currently running.", "info");
					return;
				}
				const lines = ["Running shell commands:"];
				for (const [id, cmd] of running) {
					lines.push(`  ${truncate(cmd.command, 70)} (${formatDuration(Date.now() - cmd.startedAt)})`);
				}
				ctx.ui.notify(lines.join("\n"), "info");
				return;
			}
			let n = Number.parseInt(parts[0] ?? "15", 10);
			if (!Number.isFinite(n) || n <= 0) n = 15;
			const entries = history.slice(-n);
			if (entries.length === 0) {
				ctx.ui.notify("No shell commands recorded this session yet.", "info");
				return;
			}
			ctx.ui.notify(formatEntries(entries, "Shell history (this session)"), "info");
		},
	});

	/* ---- shell_monitor tool (for the agent) ---- */
	pi.registerTool({
		name: "shell_monitor",
		label: "Shell Monitor",
		description:
			"Inspect recent shell commands the agent or user has run, including timing, exit status, and a short output snippet. Use this to review what shell commands have already been executed in this session. Returns the most recent commands as structured text.",
		promptSnippet: "Review recent shell commands (timing, exit status, output snippets)",
		promptGuidelines: ["Use shell_monitor to review recently executed shell commands before re-running them."],
		parameters: Type.Object({
			count: Type.Optional(Type.Number({ description: "Number of recent commands to return (default 10, max 50)" })),
			source: Type.Optional(StringEnum(["agent", "user", "all"] as const, { description: "Filter by source: 'agent' (bash tool), 'user' (! commands), or 'all' (default)" })),
		}),
		async execute(_id, params) {
			const p = params as { count?: number; source?: "agent" | "user" | "all" };
			let count = p.count ?? 10;
			if (!Number.isFinite(count) || count <= 0) count = 10;
			if (count > 50) count = 50;
			const src = p.source ?? "all";
			let entries = history.slice(-count * 4); // over-fetch then filter
			if (src !== "all") entries = entries.filter((e) => e.source === src);
			entries = entries.slice(-count);
			if (entries.length === 0) {
				return { content: [{ type: "text", text: "No shell commands recorded this session." }] };
			}
			const lines = entries.map((e) => {
				const dur = e.durationMs != null ? formatDuration(e.durationMs) : "—";
				const code = e.exitCode != null ? (e.exitCode === 0 ? "ok" : `exit ${e.exitCode}`) : e.isError ? "error" : "?";
				const snip = e.snippet ? ` :: ${e.snippet}` : "";
				return `[${e.source}] ${formatTime(e.startedAt)} ${dur} ${code} $ ${truncate(e.command, 120)}${snip}`;
			});
			return {
				content: [{ type: "text", text: `Recent shell commands (${entries.length}):\n${lines.join("\n")}` }],
				details: { count: entries.length, entries },
			};
		},
	});

	/* ---- message renderer for notifications ---- */
	pi.registerMessageRenderer(MESSAGE_TYPE, (message, _options, theme) => {
		const content =
			typeof message.content === "string"
				? message.content
				: Array.isArray(message.content)
					? message.content
							.filter((c): c is { type: "text"; text: string } => typeof c === "object" && c !== null && c.type === "text")
							.map((c) => c.text)
							.join("\n")
					: "";
		return new Text(theme.fg("muted", content), 0, 0);
	});
}

function formatEntries(entries: ShellEntry[], title: string): string {
	const header = `${title} (${entries.length})`;
	const lines = entries.map((e) => entryLine(e, 100));
	return [header, ...lines].join("\n");
}
