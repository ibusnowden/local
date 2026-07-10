/**
 * tasks.ts — persistent task list for long-horizon work (à la Claude Code).
 *
 * Gives the agent a `tasks` tool to track multi-step work. The list is
 * persisted as session entries, so it SURVIVES context compaction: after a
 * compact, the agent can call tasks(action:"list") to recover exactly where
 * it was instead of re-deriving the plan from a lossy summary.
 *
 * Tool (for the agent):
 *   tasks(action: "add",    subject: "...")            Add a task (status pending)
 *   tasks(action: "start",  id: N)                     Mark task N in_progress
 *   tasks(action: "done",   id: N)                     Mark task N completed
 *   tasks(action: "update", id: N, subject: "...")     Reword task N
 *   tasks(action: "list")                              List all tasks
 *   tasks(action: "clear")                             Remove completed tasks
 *
 * Command (for the user):
 *   /tasks              Show the task list
 *   /tasks clear        Remove completed tasks
 *   /tasks reset        Delete ALL tasks
 *
 * A widget above the editor shows open tasks while any exist.
 */
import type {
	ExtensionAPI,
	ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { StringEnum } from "@earendil-works/pi-ai";
import { Text } from "@earendil-works/pi-tui";
import { Type } from "typebox";

const STATE_TYPE = "tasks-state";

type TaskStatus = "pending" | "in_progress" | "completed";

interface TaskItem {
	id: number;
	subject: string;
	status: TaskStatus;
}

interface TasksState {
	nextId: number;
	items: TaskItem[];
}

function defaultState(): TasksState {
	return { nextId: 1, items: [] };
}

const ICON: Record<TaskStatus, string> = {
	pending: "☐",
	in_progress: "◐",
	completed: "☑",
};

function formatList(state: TasksState): string {
	if (state.items.length === 0) return "No tasks. Use tasks(action:\"add\", subject:\"…\") to create one.";
	return state.items
		.map((t) => `${ICON[t.status]} #${t.id} ${t.subject}${t.status === "in_progress" ? " (in progress)" : ""}`)
		.join("\n");
}

export default function tasksExtension(pi: ExtensionAPI): void {
	let state: TasksState = defaultState();

	function persist(): void {
		try {
			pi.appendEntry(STATE_TYPE, { nextId: state.nextId, items: state.items.map((t) => ({ ...t })) });
		} catch {
			// appendEntry can fail in some modes; ignore.
		}
	}

	function updateWidget(ctx: ExtensionContext): void {
		const open = state.items.filter((t) => t.status !== "completed");
		if (open.length === 0) {
			ctx.ui.setWidget("tasks", undefined);
			ctx.ui.setStatus("tasks", undefined);
			return;
		}
		const lines = open.slice(0, 6).map((t) => `${ICON[t.status]} #${t.id} ${t.subject.slice(0, 80)}`);
		if (open.length > 6) lines.push(`… and ${open.length - 6} more`);
		ctx.ui.setWidget("tasks", lines);
		const doing = state.items.find((t) => t.status === "in_progress");
		ctx.ui.setStatus("tasks", doing ? `☰ ${open.length} open · ${doing.subject.slice(0, 40)}` : `☰ ${open.length} task${open.length === 1 ? "" : "s"} open`);
	}

	function restore(entries: unknown[]): TasksState {
		const list = Array.isArray(entries) ? entries : [];
		for (let i = list.length - 1; i >= 0; i--) {
			const entry = list[i] as { type?: string; customType?: string; data?: Partial<TasksState> };
			if (entry && entry.type === "custom" && entry.customType === STATE_TYPE && entry.data) {
				const d = entry.data;
				const items = Array.isArray(d.items)
					? d.items
							.filter((t): t is TaskItem => !!t && typeof t === "object" && typeof (t as TaskItem).subject === "string")
							.map((t) => ({
								id: typeof t.id === "number" ? t.id : 0,
								subject: t.subject,
								status: t.status === "in_progress" || t.status === "completed" ? t.status : "pending",
							}))
					: [];
				return { nextId: typeof d.nextId === "number" && d.nextId > 0 ? d.nextId : items.length + 1, items };
			}
		}
		return defaultState();
	}

	pi.registerTool({
		name: "tasks",
		label: "Task List",
		description:
			"Persistent task list for multi-step work. Actions: add (subject required), start (id), done (id), update (id + subject), list, clear (removes completed). The list survives context compaction — call tasks(action:\"list\") after a compaction to recover the plan. Use it to track any task with 3+ steps: add tasks up front, mark one in_progress before working on it, mark it done immediately after finishing.",
		promptSnippet: "Track multi-step work in the persistent task list",
		promptGuidelines: [
			"For any work with 3+ distinct steps, track it with the tasks tool: add the steps, mark one in_progress before starting it, mark it done when finished.",
			"After a context compaction, call tasks(action:\"list\") to recover the current plan instead of re-deriving it.",
		],
		parameters: Type.Object({
			action: StringEnum(["add", "start", "done", "update", "list", "clear"] as const, {
				description: "add: new task (subject required). start/done: change status of task <id>. update: reword task <id>. list: show all. clear: drop completed tasks.",
			}),
			id: Type.Optional(Type.Number({ description: "Task id for start/done/update" })),
			subject: Type.Optional(Type.String({ description: "Task text for add/update" })),
		}),
		async execute(_id, params, _signal, _onUpdate, ctx) {
			const p = params as { action: string; id?: number; subject?: string };
			const fail = (text: string) => ({ content: [{ type: "text" as const, text }], isError: true });
			const byId = (id: number | undefined) => state.items.find((t) => t.id === id);

			switch (p.action) {
				case "add": {
					const subject = (p.subject ?? "").trim();
					if (!subject) return fail("add requires a non-empty subject.");
					const item: TaskItem = { id: state.nextId++, subject, status: "pending" };
					state.items.push(item);
					persist();
					updateWidget(ctx);
					return { content: [{ type: "text", text: `Added #${item.id}: ${subject}\n\n${formatList(state)}` }] };
				}
				case "start":
				case "done": {
					const item = byId(p.id);
					if (!item) return fail(`No task with id ${p.id}. Current list:\n${formatList(state)}`);
					item.status = p.action === "start" ? "in_progress" : "completed";
					persist();
					updateWidget(ctx);
					return { content: [{ type: "text", text: formatList(state) }] };
				}
				case "update": {
					const item = byId(p.id);
					if (!item) return fail(`No task with id ${p.id}. Current list:\n${formatList(state)}`);
					const subject = (p.subject ?? "").trim();
					if (!subject) return fail("update requires a non-empty subject.");
					item.subject = subject;
					persist();
					updateWidget(ctx);
					return { content: [{ type: "text", text: formatList(state) }] };
				}
				case "clear": {
					const before = state.items.length;
					state.items = state.items.filter((t) => t.status !== "completed");
					persist();
					updateWidget(ctx);
					return { content: [{ type: "text", text: `Removed ${before - state.items.length} completed task(s).\n\n${formatList(state)}` }] };
				}
				case "list":
				default:
					return { content: [{ type: "text", text: formatList(state) }] };
			}
		},
		renderCall(args, theme) {
			const a = args as { action?: string; id?: number; subject?: string };
			const detail = a.subject ? `: ${a.subject.slice(0, 60)}` : a.id !== undefined ? ` #${a.id}` : "";
			return new Text(theme.fg("accent", `${theme.bold("tasks")} ${a.action ?? ""}${detail}`), 0, 0);
		},
		renderResult(result, _options, theme) {
			const text = result.content[0]?.type === "text" ? result.content[0].text : "";
			return new Text(theme.fg("muted", text), 0, 0);
		},
	});

	pi.registerCommand("tasks", {
		description: "Show the persistent task list (clear = drop completed, reset = delete all)",
		handler: async (args, ctx) => {
			const arg = (args ?? "").trim().toLowerCase();
			if (arg === "clear") {
				state.items = state.items.filter((t) => t.status !== "completed");
				persist();
				updateWidget(ctx);
			} else if (arg === "reset") {
				state = defaultState();
				persist();
				updateWidget(ctx);
				ctx.ui.notify("Task list reset.", "info");
				return;
			}
			ctx.ui.notify(formatList(state), "info");
		},
	});

	pi.on("session_start", async (_event, ctx) => {
		state = restore(ctx.sessionManager.getEntries());
		updateWidget(ctx);
	});
}
