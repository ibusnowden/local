/**
 * usage.ts — Token usage tracking with /usage command (daily, weekly, monthly).
 *
 * Records every assistant turn's token usage to a persistent JSONL log and
 * surfaces aggregated totals via the /usage command and the usage tool.
 *
 * Commands:
 *   /usage                Show today, this week, this month, all-time, and session totals
 *   /usage today          Show only today's totals
 *   /usage day            Show a per-day breakdown (last 14 days)
 *   /usage week           Show a per-week breakdown (last 8 weeks)
 *   /usage month          Show a per-month breakdown (last 12 months)
 *   /usage all            Show all-time totals
 *   /usage session        Show only the current session totals
 *   /usage models         Show a per-model all-time breakdown
 *   /usage help           Show help
 *
 * Tool:
 *   usage                 Query token usage totals (daily, weekly, monthly, all-time, session)
 *
 * The log is stored at <config-dir>/usage.jsonl (default ~/.pi/agent/usage.jsonl),
 * one JSON object per assistant turn.
 */
import type {
	ExtensionAPI,
	ExtensionContext,
	TurnEndEvent,
} from "@earendil-works/pi-coding-agent";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { StringEnum } from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

const MESSAGE_TYPE = "usage";

interface UsageRecord {
	ts: number;
	provider: string;
	model: string;
	responseId?: string;
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	cost: number;
}

interface Totals {
	input: number;
	output: number;
	cacheRead: number;
	cacheWrite: number;
	totalTokens: number;
	cost: number;
	turns: number;
}

function emptyTotals(): Totals {
	return { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: 0, turns: 0 };
}

function addRecord(t: Totals, r: UsageRecord): void {
	t.input += r.input;
	t.output += r.output;
	t.cacheRead += r.cacheRead;
	t.cacheWrite += r.cacheWrite;
	t.totalTokens += r.totalTokens;
	t.cost += r.cost;
	t.turns += 1;
}

/* -------------------------------------------------------------------------- */
/* Config dir + log file                                                       */
/* -------------------------------------------------------------------------- */

function configDir(): string {
	return process.env.PI_CODING_AGENT_DIR || path.join(os.homedir(), ".pi", "agent");
}

function logFile(): string {
	return path.join(configDir(), "usage.jsonl");
}

function appendToLog(record: UsageRecord): void {
	const line = JSON.stringify(record) + "\n";
	fs.promises.appendFile(logFile(), line, { encoding: "utf-8" }).catch(() => {
		// ignore write errors
	});
}

function readLog(): UsageRecord[] {
	try {
		const raw = fs.readFileSync(logFile(), "utf-8");
		const records: UsageRecord[] = [];
		for (const line of raw.split("\n")) {
			if (!line.trim()) continue;
			try {
				records.push(JSON.parse(line) as UsageRecord);
			} catch {
				// skip malformed
			}
		}
		return records;
	} catch {
		return [];
	}
}

/* -------------------------------------------------------------------------- */
/* Date helpers (local time)                                                   */
/* -------------------------------------------------------------------------- */

function startOfDay(ts: number): number {
	const d = new Date(ts);
	d.setHours(0, 0, 0, 0);
	return d.getTime();
}

function startOfWeek(ts: number): number {
	// Week starts on Monday.
	const d = new Date(ts);
	d.setHours(0, 0, 0, 0);
	const day = d.getDay(); // 0 = Sunday ... 6 = Saturday
	const offset = day === 0 ? 6 : day - 1;
	d.setDate(d.getDate() - offset);
	return d.getTime();
}

function startOfMonth(ts: number): number {
	const d = new Date(ts);
	d.setHours(0, 0, 0, 0);
	d.setDate(1);
	return d.getTime();
}

function dayKey(ts: number): string {
	const d = new Date(ts);
	return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function weekKey(ts: number): string {
	const start = startOfWeek(ts);
	const d = new Date(start);
	return `${d.getFullYear()}-W${String(getWeekNumber(d)).padStart(2, "0")}`;
}

function monthKey(ts: number): string {
	const d = new Date(ts);
	return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}`;
}

function getWeekNumber(d: Date): number {
	// ISO week number.
	const target = new Date(d.valueOf());
	const dayNr = (d.getDay() + 6) % 7;
	target.setDate(target.getDate() - dayNr + 3);
	const firstThursday = target.valueOf();
	target.setMonth(0, 1);
	if (target.getDay() !== 4) {
		target.setMonth(0, 1 + ((4 - target.getDay()) + 7) % 7);
	}
	return 1 + Math.ceil((firstThursday - target.valueOf()) / 604800000);
}

function formatDate(ts: number): string {
	return new Date(ts).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

/* -------------------------------------------------------------------------- */
/* Number formatting                                                           */
/* -------------------------------------------------------------------------- */

function fmt(n: number): string {
	const abs = Math.abs(n);
	if (abs < 1000) return String(n);
	if (abs < 1_000_000) return `${(n / 1_000).toFixed(1)}k`;
	if (abs < 1_000_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
	return `${(n / 1_000_000_000).toFixed(2)}G`;
}

function fmtCost(n: number): string {
	if (n === 0) return "$0.00";
	if (abs(n) < 0.01) return `$${n.toFixed(4)}`;
	return `$${n.toFixed(2)}`;
}

function abs(n: number): number {
	return n < 0 ? -n : n;
}

/* -------------------------------------------------------------------------- */
/* Session usage (from session entries)                                        */
/* -------------------------------------------------------------------------- */

function sessionTotals(ctx: ExtensionContext): Totals {
	const t = emptyTotals();
	try {
		for (const entry of ctx.sessionManager.getBranch()) {
			if (entry.type !== "message") continue;
			const msg = (entry as { message?: { role?: string; usage?: Record<string, unknown> } }).message;
			if (!msg || msg.role !== "assistant") continue;
			const u = msg.usage;
			if (!u) continue;
			t.input += num(u.input);
			t.output += num(u.output);
			t.cacheRead += num(u.cacheRead);
			t.cacheWrite += num(u.cacheWrite);
			t.totalTokens += num(u.totalTokens);
			const cost = u.cost as Record<string, number> | undefined;
			t.cost += cost ? num(cost.total) : 0;
			t.turns += 1;
		}
	} catch {
		// ignore
	}
	return t;
}

function num(v: unknown): number {
	return typeof v === "number" && Number.isFinite(v) ? v : 0;
}

/* -------------------------------------------------------------------------- */
/* Report formatting                                                           */
/* -------------------------------------------------------------------------- */

function totalsLine(label: string, t: Totals, width: number): string {
	const left = label.padEnd(width);
	const stats = `↑${fmt(t.input)} ↓${fmt(t.output)} R${fmt(t.cacheRead)} W${fmt(t.cacheWrite)}`;
	const tokens = `tokens ${fmt(t.totalTokens)}`;
	const cost = fmtCost(t.cost);
	const turns = `(${t.turns} turn${t.turns === 1 ? "" : "s"})`;
	return `${left}${stats}  ${tokens}  ${cost.padStart(8)}  ${turns}`;
}

function buildReport(ctx: ExtensionContext, scope: string): string {
	const records = readLog();
	const now = Date.now();
	const todayStart = startOfDay(now);
	const weekStart = startOfWeek(now);
	const monthStart = startOfMonth(now);

	const today = emptyTotals();
	const week = emptyTotals();
	const month = emptyTotals();
	const all = emptyTotals();

	for (const r of records) {
		addRecord(all, r);
		if (r.ts >= todayStart) addRecord(today, r);
		if (r.ts >= weekStart) addRecord(week, r);
		if (r.ts >= monthStart) addRecord(month, r);
	}

	const sess = sessionTotals(ctx);
	const labelWidth = 22;

	const lines: string[] = ["Token usage"];

	if (scope === "today") {
		lines.push(totalsLine(`Today (${formatDate(now)}):`, today, labelWidth));
		lines.push(totalsLine(`Session:`, sess, labelWidth));
		return lines.join("\n");
	}
	if (scope === "all") {
		lines.push(totalsLine(`All time:`, all, labelWidth));
		lines.push(totalsLine(`Session:`, sess, labelWidth));
		return lines.join("\n");
	}
	if (scope === "session") {
		lines.push(totalsLine(`Session:`, sess, labelWidth));
		return lines.join("\n");
	}

	if (scope === "day") {
		const byDay = new Map<string, Totals>();
		for (const r of records) {
			const k = dayKey(r.ts);
			const t = byDay.get(k) ?? emptyTotals();
			addRecord(t, r);
			byDay.set(k, t);
		}
		const keys = [...byDay.keys()].sort().reverse().slice(0, 14);
		lines.push("Per-day usage (last 14 days):");
		for (const k of keys) {
			lines.push(totalsLine(`${k}:`, byDay.get(k)!, labelWidth));
		}
		if (keys.length === 0) lines.push("(no data)");
		return lines.join("\n");
	}

	if (scope === "week") {
		const byWeek = new Map<string, Totals>();
		for (const r of records) {
			const k = weekKey(r.ts);
			const t = byWeek.get(k) ?? emptyTotals();
			addRecord(t, r);
			byWeek.set(k, t);
		}
		const keys = [...byWeek.keys()].sort().reverse().slice(0, 8);
		lines.push("Per-week usage (last 8 weeks):");
		for (const k of keys) {
			lines.push(totalsLine(`${k}:`, byWeek.get(k)!, labelWidth));
		}
		if (keys.length === 0) lines.push("(no data)");
		return lines.join("\n");
	}

	if (scope === "month") {
		const byMonth = new Map<string, Totals>();
		for (const r of records) {
			const k = monthKey(r.ts);
			const t = byMonth.get(k) ?? emptyTotals();
			addRecord(t, r);
			byMonth.set(k, t);
		}
		const keys = [...byMonth.keys()].sort().reverse().slice(0, 12);
		lines.push("Per-month usage (last 12 months):");
		for (const k of keys) {
			lines.push(totalsLine(`${k}:`, byMonth.get(k)!, labelWidth));
		}
		if (keys.length === 0) lines.push("(no data)");
		return lines.join("\n");
	}

	if (scope === "models") {
		const byModel = new Map<string, Totals>();
		for (const r of records) {
			const k = `${r.provider}/${r.model}`;
			const t = byModel.get(k) ?? emptyTotals();
			addRecord(t, r);
			byModel.set(k, t);
		}
		const entries = [...byModel.entries()].sort((a, b) => b[1].totalTokens - a[1].totalTokens);
		lines.push("Per-model usage (all time):");
		for (const [k, t] of entries) {
			lines.push(totalsLine(`${k}:`, t, labelWidth));
		}
		if (entries.length === 0) lines.push("(no data)");
		return lines.join("\n");
	}

	// Default: summary
	lines.push(totalsLine(`Today (${formatDate(now)}):`, today, labelWidth));
	lines.push(totalsLine(`This week:`, week, labelWidth));
	lines.push(totalsLine(`This month:`, month, labelWidth));
	lines.push(totalsLine(`All time:`, all, labelWidth));
	lines.push(totalsLine(`Session:`, sess, labelWidth));
	const cu = contextLine(ctx);
	if (cu) lines.push(cu);
	const fileNote = records.length === 0 ? "(no persisted data yet; usage is recorded per turn)" : `(logged ${records.length} turn${records.length === 1 ? "" : "s"} in ${logFile()})`;
	lines.push("");
	lines.push(fileNote);
	return lines.join("\n");
}

/* -------------------------------------------------------------------------- */
/* Context meter (à la Claude Code's context indicator)                        */
/* -------------------------------------------------------------------------- */

function contextLine(ctx: ExtensionContext): string {
	try {
		const cu = ctx.getContextUsage?.();
		if (!cu || cu.tokens === null || !cu.contextWindow) return "";
		const pct = cu.percent ?? Math.round((cu.tokens / cu.contextWindow) * 100);
		return `Context:                ${fmt(cu.tokens)} / ${fmt(cu.contextWindow)} tokens (${Math.round(pct)}% used)`;
	} catch {
		return "";
	}
}

function contextStatus(ctx: ExtensionContext): void {
	try {
		const cu = ctx.getContextUsage?.();
		if (!cu || cu.tokens === null || !cu.contextWindow) {
			ctx.ui.setStatus("context", undefined);
			return;
		}
		const pct = Math.round(cu.percent ?? (cu.tokens / cu.contextWindow) * 100);
		const icon = pct >= 90 ? "🔴" : pct >= 75 ? "🟡" : "⛁";
		ctx.ui.setStatus("context", `${icon} ctx ${pct}% (${fmt(cu.tokens)}/${fmt(cu.contextWindow)})`);
	} catch {
		// getContextUsage may be unavailable in some contexts; ignore.
	}
}

/* -------------------------------------------------------------------------- */
/* Extension                                                                   */
/* -------------------------------------------------------------------------- */

export default function usageExtension(pi: ExtensionAPI): void {
	const seen = new Set<string>();
	let warned75 = false;

	function recordTurn(message: AssistantMessage): void {
		const u = message.usage;
		if (!u) return;
		const record: UsageRecord = {
			ts: message.timestamp ?? Date.now(),
			provider: message.provider ?? "unknown",
			model: message.model ?? "unknown",
			responseId: message.responseId,
			input: num(u.input),
			output: num(u.output),
			cacheRead: num(u.cacheRead),
			cacheWrite: num(u.cacheWrite),
			totalTokens: num(u.totalTokens),
			cost: u.cost ? num(u.cost.total) : 0,
		};
		// Dedup by responseId (or timestamp) within the process to avoid double-counting
		// if an event fires more than once.
		const key = record.responseId || `ts:${record.ts}`;
		if (seen.has(key)) return;
		seen.add(key);
		// Bound the seen set to avoid unbounded growth over a long session.
		if (seen.size > 5000) {
			const first = seen.values().next().value;
			if (first) seen.delete(first);
		}
		appendToLog(record);
	}

	pi.on("turn_end", async (event: TurnEndEvent, ctx: ExtensionContext) => {
		const msg = event.message as AssistantMessage | undefined;
		if (!msg || msg.role !== "assistant") return;
		recordTurn(msg);
		contextStatus(ctx);
		// One-time heads-up when the window is filling; pi auto-compacts at the
		// reserve threshold, so this is informational, not an action request.
		try {
			const cu = ctx.getContextUsage?.();
			const pct = cu?.percent ?? null;
			if (pct !== null && pct >= 75 && !warned75) {
				warned75 = true;
				ctx.ui.notify(`Context is ${Math.round(pct)}% full — auto-compaction will kick in near the reserve threshold.`, "info");
			}
			if (pct !== null && pct < 60) warned75 = false;
		} catch {
			// ignore
		}
	});

	pi.on("session_start", async (_event, ctx: ExtensionContext) => {
		warned75 = false;
		contextStatus(ctx);
	});

	pi.on("session_compact", async (_event, ctx: ExtensionContext) => {
		warned75 = false;
		contextStatus(ctx);
	});

	/* ---- /usage command ---- */
	pi.registerCommand("usage", {
		description: "Show token usage: daily, weekly, monthly, all-time, and session totals",
		handler: async (args, ctx) => {
			const scope = (args ?? "").trim().toLowerCase();
			const valid = ["", "today", "day", "week", "month", "all", "session", "models", "help"];
			if (scope === "help" || scope === "?") {
				ctx.ui.notify(
					[
						"Usage command:",
						"  /usage            Today, this week, this month, all-time, and session totals",
						"  /usage today      Only today's totals",
						"  /usage day        Per-day breakdown (last 14 days)",
						"  /usage week       Per-week breakdown (last 8 weeks)",
						"  /usage month      Per-month breakdown (last 12 months)",
						"  /usage all        All-time totals",
						"  /usage session    Current session totals only",
						"  /usage models     Per-model all-time breakdown",
						"  /usage help       Show this help",
					].join("\n"),
					"info",
				);
				return;
			}
			if (scope && !valid.includes(scope)) {
				ctx.ui.notify(`Unknown scope "${scope}". Try /usage help.`, "warning");
				return;
			}
			ctx.ui.notify(buildReport(ctx, scope), "info");
		},
	});

	/* ---- usage tool (for the agent) ---- */
	pi.registerTool({
		name: "usage",
		label: "Token Usage",
		description:
			"Show token usage totals (input, output, cache read/write, total tokens, cost, turns) aggregated by day, week, month, all-time, or for the current session. Use this to report on token consumption.",
		promptSnippet: "Show token usage (daily, weekly, monthly, session)",
		promptGuidelines: ["Use the usage tool to report token usage when asked about daily, weekly, or monthly consumption."],
		parameters: Type.Object({
			scope: Type.Optional(
				StringEnum(["today", "day", "week", "month", "all", "session", "models"] as const, {
					description: "Aggregation scope: 'today', 'day' (per-day), 'week' (per-week), 'month' (per-month), 'all' (all-time), 'session' (current session), or 'models' (per-model). Defaults to a summary of all scopes.",
				}),
			),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const p = params as { scope?: string };
			const scope = (p.scope ?? "").toLowerCase();
			const valid = ["", "today", "day", "week", "month", "all", "session", "models"];
			const eff = scope && valid.includes(scope) ? scope : "";
			return { content: [{ type: "text", text: buildReport(ctx, eff) }] };
		},
	});

	/* ---- message renderer ---- */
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
		return new Text(theme.fg("accent", content), 0, 0);
	});
}
