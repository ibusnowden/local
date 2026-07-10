/**
 * autonomous.ts — Auto mode (à la Claude Code) + /loop command for pi.
 *
 * Auto mode:
 *   /auto               Toggle autonomous continue on/off.
 *   /auto on            Enable auto mode (continue after each tool-using turn).
 *   /auto off           Disable auto mode.
 *   /auto <N>           Enable auto mode with a max of N continuation turns.
 *   /auto goal <text>   Enable auto mode and immediately start working toward <text>.
 *   /auto status        Show current auto-mode state.
 *   /auto help          Show help.
 *   Ctrl+Shift+A        Toggle auto mode.
 *
 *   When auto mode is on, after each agent turn that used tools, the agent is
 *   automatically prompted to continue. It stops when a turn produces no tool
 *   calls (the agent is done), the max turn cap is reached, the agent aborts,
 *   or the user runs /auto off (or presses Escape). This lets the agent work
 *   through long, multi-step tasks without manual Enter presses.
 *
 * Loop command:
 *   /loop <N> <task>            Run <task> up to N times.
 *   /loop <task>                Run <task> repeatedly until /loop stop or Escape.
 *   /loop until "<phrase>" <task>  Run <task> until the agent's response contains <phrase>.
 *   /loop stop | /loop off      Stop the active loop.
 *   /loop status                Show loop state.
 *   /loop help                  Show help.
 *
 *   Each iteration re-sends the task as a user message and waits for the agent
 *   to finish. The loop stops on the stop phrase, the iteration cap, abort, or
 *   /loop stop. Auto mode and /loop are mutually exclusive.
 *
 * State persists across /reload and session resume (always restored paused).
 */
import type {
	AgentEndEvent,
	AgentStartEvent,
	ExtensionAPI,
	ExtensionCommandContext,
	ExtensionContext,
	ToolExecutionStartEvent,
} from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";

const STATE_TYPE = "autonomous-state";
const MESSAGE_TYPE = "autonomous";

const DEFAULT_AUTO_MAX = 25;
const DEFAULT_LOOP_MAX = 50;
const LOOP_SAFETY_MAX = 200;

interface AutonomousState {
	autoActive: boolean;
	autoIteration: number;
	autoMax: number;
	autoGoal: string;
	loopActive: boolean;
	loopIteration: number;
	loopMax: number;
	loopTask: string;
	loopStopPhrase: string;
}

function defaultState(): AutonomousState {
	return {
		autoActive: false,
		autoIteration: 0,
		autoMax: DEFAULT_AUTO_MAX,
		autoGoal: "",
		loopActive: false,
		loopIteration: 0,
		loopMax: DEFAULT_LOOP_MAX,
		loopTask: "",
		loopStopPhrase: "",
	};
}

function cloneState(s: AutonomousState): AutonomousState {
	return { ...s };
}

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */

function lastAssistant(messages: AgentMessage[]): AssistantMessage | undefined {
	for (let i = messages.length - 1; i >= 0; i--) {
		const m = messages[i];
		if (m && m.role === "assistant") return m as AssistantMessage;
	}
	return undefined;
}

function assistantText(msg: AssistantMessage | undefined): string {
	if (!msg) return "";
	const content = msg.content;
	if (!Array.isArray(content)) return "";
	return content
		.filter((c): c is { type: "text"; text: string } => !!c && typeof c === "object" && c.type === "text")
		.map((c) => c.text)
		.join("\n");
}

function phraseMatch(text: string, phrase: string): boolean {
	if (!phrase) return false;
	return text.toLowerCase().includes(phrase.toLowerCase());
}

/* -------------------------------------------------------------------------- */
/* Persistence                                                                 */
/* -------------------------------------------------------------------------- */

function persist(pi: ExtensionAPI, state: AutonomousState): void {
	try {
		pi.appendEntry(STATE_TYPE, cloneState(state));
	} catch {
		// appendEntry can fail in some modes; ignore.
	}
}

function restoreState(entries: unknown[]): AutonomousState {
	const list = Array.isArray(entries) ? entries : [];
	for (let i = list.length - 1; i >= 0; i--) {
		const entry = list[i] as { type?: string; customType?: string; data?: Partial<AutonomousState> };
		if (entry && entry.type === "custom" && entry.customType === STATE_TYPE && entry.data) {
			const d = entry.data;
			return {
				autoActive: false,
				autoIteration: typeof d.autoIteration === "number" ? d.autoIteration : 0,
				autoMax: typeof d.autoMax === "number" && d.autoMax > 0 ? d.autoMax : DEFAULT_AUTO_MAX,
				autoGoal: typeof d.autoGoal === "string" ? d.autoGoal : "",
				loopActive: false,
				loopIteration: typeof d.loopIteration === "number" ? d.loopIteration : 0,
				loopMax: typeof d.loopMax === "number" && d.loopMax > 0 ? d.loopMax : DEFAULT_LOOP_MAX,
				loopTask: typeof d.loopTask === "string" ? d.loopTask : "",
				loopStopPhrase: typeof d.loopStopPhrase === "string" ? d.loopStopPhrase : "",
			};
		}
	}
	return defaultState();
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

function autoStatusText(s: AutonomousState): string {
	if (!s.autoActive) return "";
	return `🤖 auto ${s.autoIteration}/${s.autoMax}`;
}

function loopStatusText(s: AutonomousState): string {
	if (!s.loopActive) return "";
	const max = s.loopMax >= LOOP_SAFETY_MAX ? "∞" : String(s.loopMax);
	const stop = s.loopStopPhrase ? ` until "${s.loopStopPhrase}"` : "";
	return `🔁 loop ${s.loopIteration}/${max}${stop}`;
}

function widgetLines(s: AutonomousState, phase?: string): string[] {
	const lines: string[] = [];
	if (s.autoActive) {
		lines.push(`🤖 Auto mode: on (${s.autoIteration}/${s.autoMax})`);
		if (s.autoGoal) lines.push(`   Goal: ${s.autoGoal}`);
		if (phase) lines.push(`   ${phase}`);
	}
	if (s.loopActive) {
		const max = s.loopMax >= LOOP_SAFETY_MAX ? "∞" : String(s.loopMax);
		lines.push(`🔁 Loop: ${s.loopIteration}/${max}`);
		if (s.loopTask) lines.push(`   Task: ${s.loopTask}`);
		if (s.loopStopPhrase) lines.push(`   Stop when response contains: "${s.loopStopPhrase}"`);
		if (phase) lines.push(`   ${phase}`);
	}
	return lines;
}

function updateStatus(ctx: ExtensionContext, phase?: string): void {
	const s = state;
	const parts: string[] = [];
	const at = autoStatusText(s);
	if (at) parts.push(at);
	const lt = loopStatusText(s);
	if (lt) parts.push(lt);
	if (parts.length === 0) {
		ctx.ui.setStatus("autonomous", undefined);
		ctx.ui.setWidget("autonomous", undefined);
		return;
	}
	ctx.ui.setStatus("autonomous", parts.join(" · "));
	ctx.ui.setWidget("autonomous", widgetLines(s, phase));
}

function notify(ctx: ExtensionContext, message: string, type: "info" | "warning" | "error" = "info"): void {
	ctx.ui.notify(message, type);
}

function pushMessage(content: string, details?: Record<string, unknown>): void {
	try {
		pi.sendMessage({ customType: MESSAGE_TYPE, content, display: true, details }, { deliverAs: "nextTurn" });
	} catch {
		// ignore
	}
}

/* -------------------------------------------------------------------------- */
/* Module state (closure)                                                      */
/* -------------------------------------------------------------------------- */

let state: AutonomousState = defaultState();
/** Bumped on any start/stop/clear/resume to guard in-flight continuations. */
let epoch = 0;
/** Set when a stop/clear/new-task aborts an in-flight continuation. */
let stopRequested = false;
/** Number of tool executions in the current agent run. */
let runToolCount = 0;
/** Consecutive truncated (stopReason "length") turns continued in a row. */
let lengthContinues = 0;
const MAX_LENGTH_CONTINUES = 8;
let piRef: ExtensionAPI | null = null;

/** True when the /goal extension's evaluator loop is driving the agent. */
function goalLoopActive(): boolean {
	return (globalThis as Record<string, unknown>).__piGoalActive === true;
}

function bumpEpoch(): void {
	epoch++;
}

/* -------------------------------------------------------------------------- */
/* Auto mode                                                                   */
/* -------------------------------------------------------------------------- */

function stopAuto(ctx: ExtensionContext, reason: string, notifyUser = true): void {
	if (!state.autoActive) {
		if (notifyUser) notify(ctx, "Auto mode is not active.", "info");
		return;
	}
	bumpEpoch();
	stopRequested = true;
	const wasAuto = state.autoActive;
	state.autoActive = false;
	state.autoIteration = 0;
	state.autoGoal = "";
	persist(piRef!, state);
	if (wasAuto && !ctx.isIdle()) {
		try {
			ctx.abort();
		} catch {
			// ignore
		}
	}
	updateStatus(ctx);
	if (notifyUser && wasAuto) notify(ctx, `Auto mode stopped: ${reason}`, "info");
}

function startAuto(ctx: ExtensionContext, max: number, goal?: string): void {
	if (state.loopActive) {
		notify(ctx, "Loop is active. Stop it first with /loop stop.", "warning");
		return;
	}
	if (goalLoopActive()) {
		notify(ctx, "A /goal evaluator loop is active. Use /goal stop first (or let /goal drive — it already auto-continues).", "warning");
		return;
	}
	bumpEpoch();
	stopRequested = true; // abort any in-flight continuation
	// Defer the abort below; clear runToolCount for the upcoming run.
	runToolCount = 0;
	lengthContinues = 0;

	state.autoActive = true;
	state.autoIteration = 0;
	state.autoMax = max > 0 ? max : DEFAULT_AUTO_MAX;
	state.autoGoal = goal?.trim() ?? "";
	stopRequested = false;
	persist(piRef!, state);
	updateStatus(ctx, "active");
	notify(ctx, `Auto mode enabled (max ${state.autoMax} turns).${goal ? " Starting goal…" : ""}`, "info");

	if (goal && goal.trim()) {
		const kickoff = [
			"Auto mode is enabled. Work toward the following goal autonomously.",
			"",
			`Goal: ${goal.trim()}`,
			"",
			"Use your tools to make progress. After each step you will be prompted to continue automatically. Stop calling tools and write a concise final summary when the goal is fully achieved. Do not ask questions; make reasonable assumptions and proceed.",
		].join("\n");
		try {
			piRef!.sendUserMessage(kickoff, { deliverAs: "followUp" });
		} catch {
			notify(ctx, "Failed to send the goal message.", "error");
		}
	}
}

function continueAuto(ctx: ExtensionContext, messages: AgentMessage[]): void {
	if (!state.autoActive) return;
	const last = lastAssistant(messages);
	if (last && (last.stopReason === "aborted" || last.stopReason === "error")) {
		stopAuto(ctx, `agent ${last.stopReason}`);
		return;
	}
	// Truncated by the max-output-token cap: the turn isn't over, the model was
	// cut off mid-answer. Continue it without consuming an iteration. (Context-
	// WALL length stops are converted to compaction+retry by the pi-ai Case-4
	// overflow patch before this handler sees them.)
	if (last && last.stopReason === "length") {
		if (lengthContinues >= MAX_LENGTH_CONTINUES) {
			stopAuto(ctx, `${MAX_LENGTH_CONTINUES} consecutive truncated turns — raise maxTokens or check the model`);
			return;
		}
		lengthContinues += 1;
		updateStatus(ctx, `continuing truncated turn (${lengthContinues}/${MAX_LENGTH_CONTINUES})`);
		try {
			piRef!.sendUserMessage(
				"Your last response was cut off by the output-token limit. Continue exactly where you left off; do not restart or re-explain completed work.",
				{ deliverAs: "followUp" },
			);
		} catch {
			stopAuto(ctx, "failed to queue truncation continue");
		}
		return;
	}
	lengthContinues = 0;
	if (state.autoIteration >= state.autoMax) {
		stopAuto(ctx, `reached max turns (${state.autoMax})`);
		notify(ctx, `🤖 Auto mode reached the turn cap (${state.autoMax}). Run /auto <N> for more or /auto goal <text> to continue.`, "warning");
		return;
	}
	// If the agent produced a final answer with no tool calls this run, it's done.
	if (runToolCount === 0) {
		stopAuto(ctx, "agent finished (no further tool calls)", false);
		pushMessage("🤖 Auto mode: the agent finished without further tool calls. Task complete.");
		notify(ctx, "🤖 Auto mode: agent finished.", "info");
		return;
	}
	state.autoIteration += 1;
	persist(piRef!, state);
	updateStatus(ctx, `continuing ${state.autoIteration}/${state.autoMax}`);
	const prompt = state.autoGoal
		? [
				"Continue working toward the goal autonomously. Do not repeat completed work.",
				"Before ending your turn, check your last paragraph: if it is a plan, a question, or a promise about work you have not done, do that work now with tool calls instead.",
				"End your turn only when the goal is complete or you are blocked on input only the user can provide — then stop calling tools and write a concise final summary.",
			].join(" ")
		: [
				"Continue working autonomously. Do not ask questions; make reasonable assumptions and proceed.",
				"Before ending your turn, check your last paragraph: if it is a plan, a question, or a promise about work you have not done, do that work now with tool calls instead.",
				"End your turn only when the task is complete — then stop calling tools and write a concise final summary.",
			].join(" ");
	try {
		piRef!.sendUserMessage(prompt, { deliverAs: "followUp" });
	} catch {
		stopAuto(ctx, "failed to queue continuation");
		notify(ctx, "Auto mode could not queue the next step; stopping.", "error");
	}
}

/* -------------------------------------------------------------------------- */
/* Loop                                                                        */
/* -------------------------------------------------------------------------- */

function stopLoop(ctx: ExtensionContext, reason: string, notifyUser = true): void {
	if (!state.loopActive) {
		if (notifyUser) notify(ctx, "No loop is active.", "info");
		return;
	}
	bumpEpoch();
	stopRequested = true;
	const wasLoop = state.loopActive;
	state.loopActive = false;
	state.loopIteration = 0;
	state.loopTask = "";
	state.loopStopPhrase = "";
	persist(piRef!, state);
	if (wasLoop && !ctx.isIdle()) {
		try {
			ctx.abort();
		} catch {
			// ignore
		}
	}
	updateStatus(ctx);
	if (notifyUser) notify(ctx, `Loop stopped: ${reason}`, "info");
}

function startLoop(ctx: ExtensionContext, task: string, max: number, stopPhrase?: string): void {
	if (state.autoActive) {
		notify(ctx, "Auto mode is active. Stop it first with /auto off.", "warning");
		return;
	}
	if (goalLoopActive()) {
		notify(ctx, "A /goal evaluator loop is active. Use /goal stop first.", "warning");
		return;
	}
	const trimmedTask = task.trim();
	if (!trimmedTask) {
		notify(ctx, "Loop task cannot be empty.", "error");
		return;
	}
	bumpEpoch();
	stopRequested = true;
	runToolCount = 0;
	lengthContinues = 0;
	state.loopActive = true;
	state.loopIteration = 1;
	state.loopMax = max > 0 ? max : LOOP_SAFETY_MAX;
	state.loopTask = trimmedTask;
	state.loopStopPhrase = stopPhrase?.trim() ?? "";
	stopRequested = false;
	persist(piRef!, state);
	updateStatus(ctx, `iteration 1/${state.loopMax >= LOOP_SAFETY_MAX ? "∞" : state.loopMax}`);
	const label = state.loopStopPhrase ? ` until "${state.loopStopPhrase}"` : "";
	notify(ctx, `Loop started: ${state.loopMax >= LOOP_SAFETY_MAX ? "∞" : state.loopMax} iteration(s)${label}.`, "info");
	try {
		piRef!.sendUserMessage(formatLoopMessage(trimmedTask, 1, state.loopMax, stopPhrase), { deliverAs: "followUp" });
	} catch {
		stopLoop(ctx, "failed to send task", false);
		notify(ctx, "Loop failed to send the task message.", "error");
	}
}

function formatLoopMessage(task: string, iteration: number, max: number, stopPhrase?: string): string {
	const maxLabel = max >= LOOP_SAFETY_MAX ? "∞" : String(max);
	const lines = [`[Loop iteration ${iteration}/${maxLabel}] ${task}`];
	if (stopPhrase && stopPhrase.trim()) {
		lines.push(`(Loop will stop when your response contains: "${stopPhrase.trim()}")`);
	}
	return lines.join("\n");
}

function continueLoop(ctx: ExtensionContext, messages: AgentMessage[]): void {
	if (!state.loopActive) return;
	const last = lastAssistant(messages);
	if (last && (last.stopReason === "aborted" || last.stopReason === "error")) {
		stopLoop(ctx, `agent ${last.stopReason}`);
		return;
	}
	// Truncated by the max-output-token cap: finish the current iteration
	// before judging the stop phrase or moving to the next one.
	if (last && last.stopReason === "length") {
		if (lengthContinues >= MAX_LENGTH_CONTINUES) {
			stopLoop(ctx, `${MAX_LENGTH_CONTINUES} consecutive truncated turns — raise maxTokens or check the model`);
			return;
		}
		lengthContinues += 1;
		updateStatus(ctx, `continuing truncated turn (${lengthContinues}/${MAX_LENGTH_CONTINUES})`);
		try {
			piRef!.sendUserMessage(
				"Your last response was cut off by the output-token limit. Continue exactly where you left off; do not restart the loop task.",
				{ deliverAs: "followUp" },
			);
		} catch {
			stopLoop(ctx, "failed to queue truncation continue", false);
		}
		return;
	}
	lengthContinues = 0;
	// Stop-phrase check on the last assistant response.
	if (state.loopStopPhrase) {
		const text = assistantText(last);
		if (phraseMatch(text, state.loopStopPhrase)) {
			stopLoop(ctx, `stop phrase matched ("${state.loopStopPhrase}")`, false);
			pushMessage(`🔁 Loop stopped: the response contained the stop phrase "${state.loopStopPhrase}".`);
			notify(ctx, "🔁 Loop stop condition met.", "info");
			return;
		}
	}
	if (state.loopIteration >= state.loopMax) {
		stopLoop(ctx, `reached iteration cap (${state.loopMax})`, false);
		notify(ctx, `🔁 Loop reached the iteration cap (${state.loopMax}).`, "warning");
		return;
	}
	state.loopIteration += 1;
	persist(piRef!, state);
	updateStatus(ctx, `iteration ${state.loopIteration}/${state.loopMax >= LOOP_SAFETY_MAX ? "∞" : state.loopMax}`);
	try {
		piRef!.sendUserMessage(
			formatLoopMessage(state.loopTask, state.loopIteration, state.loopMax, state.loopStopPhrase || undefined),
			{ deliverAs: "followUp" },
		);
	} catch {
		stopLoop(ctx, "failed to queue next iteration", false);
		notify(ctx, "Loop could not queue the next iteration; stopping.", "error");
	}
}

/* -------------------------------------------------------------------------- */
/* Arg parsing                                                                 */
/* -------------------------------------------------------------------------- */

function parseAutoArgs(args: string): { action: "toggle" | "on" | "off" | "status" | "help" | "start"; max?: number; goal?: string } {
	const trimmed = (args ?? "").trim();
	if (trimmed === "" ) return { action: "toggle" };
	const lower = trimmed.toLowerCase();
	if (lower === "on" || lower === "enable" || lower === "start") return { action: "on" };
	if (lower === "off" || lower === "disable" || lower === "stop") return { action: "off" };
	if (lower === "status") return { action: "status" };
	if (lower === "help" || lower === "?") return { action: "help" };
	if (lower === "goal" || lower.startsWith("goal ")) {
		return { action: "start", goal: trimmed.slice(4).trim() };
	}
	// Numeric max?
	const n = Number.parseInt(trimmed, 10);
	if (Number.isFinite(n) && n > 0 && /^\d+$/.test(trimmed)) {
		return { action: "start", max: n };
	}
	// Anything else: treat as a goal (convenience).
	return { action: "start", goal: trimmed };
}

interface ParsedLoop {
	action: "run" | "stop" | "status" | "help";
	task?: string;
	max?: number;
	stopPhrase?: string;
}

function parseLoopArgs(args: string): ParsedLoop {
	const trimmed = (args ?? "").trim();
	if (trimmed === "" ) return { action: "help" };
	const lower = trimmed.toLowerCase();
	if (lower === "stop" || lower === "off" || lower === "cancel") return { action: "stop" };
	if (lower === "status") return { action: "status" };
	if (lower === "help" || lower === "?") return { action: "help" };

	// /loop until "<phrase>" <task>   or   /loop until <phrase> <task>
	if (lower === "until" || lower.startsWith("until ")) {
		const rest = trimmed.slice(5).trim();
		if (!rest) return { action: "help" };
		let phrase: string;
		let task: string;
		if (rest.startsWith('"')) {
			const end = rest.indexOf('"', 1);
			if (end === -1) {
				phrase = rest.slice(1);
				task = "";
			} else {
				phrase = rest.slice(1, end);
				task = rest.slice(end + 1).trim();
			}
		} else {
			const sp = rest.indexOf(" ");
			if (sp === -1) {
				phrase = rest;
				task = "";
			} else {
				phrase = rest.slice(0, sp);
				task = rest.slice(sp + 1).trim();
			}
		}
		if (!task) return { action: "run", task: phrase, stopPhrase: "done" }; // degenerate; treat phrase as task
		return { action: "run", task, stopPhrase: phrase };
	}

	// /loop <N> <task>
	const m = trimmed.match(/^(\d+)\s+(.*)$/s);
	if (m) {
		const n = Number.parseInt(m[1], 10);
		if (n > 0 && m[2].trim()) return { action: "run", task: m[2].trim(), max: n };
		if (n > 0 && !m[2].trim()) return { action: "help" };
	}

	// /loop <task>
	return { action: "run", task: trimmed };
}

function autoHelp(): string {
	return [
		"Auto mode — autonomous continuation (à la Claude Code):",
		"  /auto               Toggle auto mode on/off",
		"  /auto on            Enable auto mode",
		"  /auto off           Disable auto mode",
		"  /auto <N>           Enable with a max of N continuation turns",
		"  /auto goal <text>   Enable and start working toward <text>",
		"  /auto status        Show current state",
		"  /auto help          Show this help",
		"  Ctrl+Shift+A        Toggle auto mode",
		"",
		"Loop command — run a task repeatedly:",
		"  /loop <N> <task>            Run <task> up to N times",
		"  /loop <task>                Run <task> until /loop stop or Escape",
		'  /loop until "<phrase>" <task>  Run until the response contains <phrase>',
		"  /loop stop | /loop off      Stop the active loop",
		"  /loop status                Show loop state",
		"  /loop help                  Show this help",
	].join("\n");
}

/* -------------------------------------------------------------------------- */
/* Extension setup                                                             */
/* -------------------------------------------------------------------------- */

export default function autonomousExtension(pi: ExtensionAPI): void {
	piRef = pi;

	async function ensureIdle(ctx: ExtensionCommandContext): Promise<void> {
		if (!ctx.isIdle()) {
			try {
				ctx.abort();
			} catch {
				// ignore
			}
			await ctx.waitForIdle();
		}
	}

	/* ---- /auto command ---- */
	pi.registerCommand("auto", {
		description: "Toggle auto mode (autonomous continuation) or manage it",
		handler: async (args, ctx) => {
			const parsed = parseAutoArgs(args);
			switch (parsed.action) {
				case "toggle":
					if (state.autoActive) {
						stopAuto(ctx, "toggled off");
					} else {
						await ensureIdle(ctx);
						startAuto(ctx, state.autoMax);
					}
					return;
				case "on":
					await ensureIdle(ctx);
					startAuto(ctx, state.autoMax);
					return;
				case "off":
					stopAuto(ctx, "disabled");
					return;
				case "status":
					showAutoStatus(ctx);
					return;
				case "help":
					notify(ctx, autoHelp(), "info");
					return;
				case "start":
					await ensureIdle(ctx);
					startAuto(ctx, parsed.max ?? state.autoMax, parsed.goal);
					return;
			}
		},
	});

	/* ---- /loop command ---- */
	pi.registerCommand("loop", {
		description: "Run a task in a loop, or manage the active loop",
		handler: async (args, ctx) => {
			const parsed = parseLoopArgs(args);
			switch (parsed.action) {
				case "stop":
					stopLoop(ctx, "stopped by user");
					return;
				case "status":
					showLoopStatus(ctx);
					return;
				case "help":
					notify(ctx, autoHelp(), "info");
					return;
				case "run":
					if (!parsed.task) {
						notify(ctx, "Loop task cannot be empty. Usage: /loop <N> <task>", "error");
						return;
					}
					if (!ctx.isIdle()) {
						notify(ctx, "Aborting current task to start the loop…", "info");
						try {
							ctx.abort();
						} catch {
							// ignore
						}
						await ctx.waitForIdle();
					}
					startLoop(ctx, parsed.task, parsed.max ?? 0, parsed.stopPhrase);
					return;
			}
		},
	});

	/* ---- Ctrl+Shift+A shortcut: toggle auto ---- */
	try {
		pi.registerShortcut("ctrl+shift+a", {
			description: "Toggle auto mode",
			handler: async (ctx) => {
				if (state.autoActive) {
					stopAuto(ctx, "toggled off");
				} else {
					startAuto(ctx, state.autoMax);
				}
			},
		});
	} catch {
		// Shortcut registration may fail if the binding is taken; ignore.
	}

	/* ---- autonomous_status tool (lets the agent recall state) ---- */
	pi.registerTool({
		name: "autonomous_status",
		label: "Autonomous Status",
		description:
			"Get the current auto-mode and /loop state: whether autonomous continuation is active, the current iteration, max iterations, and the active loop task or goal. Use when working under /auto or /loop.",
		promptSnippet: "Check the current /auto or /loop state",
		promptGuidelines: ["Use autonomous_status to recall whether auto mode or a /loop is active and its iteration count."],
		parameters: Type.Object({}),
		async execute() {
			return { content: [{ type: "text", text: formatStatusForAgent(state) }] };
		},
	});

	/* ---- Message renderer ---- */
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

	/* ---- Event handlers ---- */
	pi.on("agent_start", async (_event: AgentStartEvent, _ctx: ExtensionContext) => {
		runToolCount = 0;
	});

	pi.on("tool_execution_start", async (event: ToolExecutionStartEvent, _ctx: ExtensionContext) => {
		runToolCount += 1;
	});

	pi.on("agent_end", async (event: AgentEndEvent, ctx: ExtensionContext) => {
		// If the /goal evaluator loop is driving the agent, never double-drive:
		// two extensions injecting follow-ups at agent_end would interleave and
		// spin the agent between two different "continue" directives.
		if (goalLoopActive()) return;
		// If the user queued a manual message, yield to it.
		try {
			if (ctx.hasPendingMessages?.()) return;
		} catch {
			// hasPendingMessages may be unavailable in some contexts; ignore.
		}
		if (state.autoActive) {
			continueAuto(ctx, event.messages);
		} else if (state.loopActive) {
			continueLoop(ctx, event.messages);
		}
	});

	/* ---- Status helpers ---- */
	function showAutoStatus(ctx: ExtensionContext): void {
		if (!state.autoActive) {
			notify(ctx, `Auto mode: off (max ${state.autoMax}). Use /auto to enable.`, "info");
			return;
		}
		notify(
			ctx,
			[`Auto mode: on`, `Iteration: ${state.autoIteration}/${state.autoMax}`, state.autoGoal ? `Goal: ${state.autoGoal}` : ""].filter(Boolean).join("\n"),
			"info",
		);
	}

	function showLoopStatus(ctx: ExtensionContext): void {
		if (!state.loopActive) {
			notify(ctx, "Loop: inactive.", "info");
			return;
		}
		const max = state.loopMax >= LOOP_SAFETY_MAX ? "∞" : String(state.loopMax);
		notify(
			ctx,
			[
				`Loop: active`,
				`Iteration: ${state.loopIteration}/${max}`,
				`Task: ${state.loopTask}`,
				state.loopStopPhrase ? `Stop phrase: "${state.loopStopPhrase}"` : "",
			].filter(Boolean).join("\n"),
			"info",
		);
	}

	/* ---- Session lifecycle: restore and clean up ---- */
	pi.on("session_start", async (_event, ctx) => {
		const entries = ctx.sessionManager.getEntries();
		state = restoreState(entries);
		stopRequested = false;
		runToolCount = 0;
		lengthContinues = 0;
		bumpEpoch();
		updateStatus(ctx);
	});

	pi.on("session_shutdown", async () => {
		stopRequested = true;
		// Persist a paused state so resume never auto-starts.
		if (state.autoActive || state.loopActive) {
			state.autoActive = false;
			state.loopActive = false;
			persist(pi, state);
		}
	});
}

function formatStatusForAgent(s: AutonomousState): string {
	const lines: string[] = [];
	if (!s.autoActive && !s.loopActive) return "No autonomous mode is active. Auto mode and /loop are both inactive.";
	if (s.autoActive) {
		lines.push(`Auto mode: active (iteration ${s.autoIteration}/${s.autoMax})`);
		if (s.autoGoal) lines.push(`Goal: ${s.autoGoal}`);
	}
	if (s.loopActive) {
		const max = s.loopMax >= LOOP_SAFETY_MAX ? "∞" : String(s.loopMax);
		lines.push(`Loop: active (iteration ${s.loopIteration}/${max})`);
		if (s.loopTask) lines.push(`Task: ${s.loopTask}`);
		if (s.loopStopPhrase) lines.push(`Stop phrase: "${s.loopStopPhrase}"`);
	}
	return lines.join("\n");
}
