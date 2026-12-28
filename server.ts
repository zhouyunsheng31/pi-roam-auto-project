// Auto Project on the server, v5: keeps a Default project below Pi's root; on the first sweep of a new state, moves
// every live session (from root, projects and other workspaces) back into Default, keeping the other projects as empty
// candidates; then sweeps all sessions, reads each session's full main conversation through AgentConversation (every
// page of entries, user and assistant text, tool output left out), summarizes and titles it with DeepSeek (chunked
// when long), asks Jev (jev-1.16) where it belongs from that summary, creates a new project when asked, and moves the
// session only when its parent differs from the chosen project. An older state file is backed up first
// (`state.v3.bak.json`, `state.v2.bak.json` or `state.v1.bak.json`); failures are logged and retried on the next sweep.

import { randomUUID } from "node:crypto";
import { appendFile, mkdir, readFile, rename, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import {
	contribute,
	type Ctx,
	defineFacet,
	type PiRoamPrincipal,
	type Reference,
	reportError,
	sessionOf,
	sleep,
	Workspace,
	type WorkspaceId,
	withCancel,
	withTicks,
} from "@earendil-works/pi-roam/v1";
import { Project } from "@earendil-works/pi-roam/v1/coding";
import { type ConversationKey, inputAuthor, saidParts } from "@earendil-works/pi-roam/v1/harness";
import { makeWorkspace, ServerRuntime, Things } from "@earendil-works/pi-roam/v1/server";
import { AgentConversation, ChatEntry, SessionWorkspace } from "@earendil-works/pi-roam/v1/sessions";
import { autoProjectPlugin } from "./plugin.ts";

/** How long the loop waits between sweeps. */
const SWEEP_INTERVAL_MS = 10_000;
/** How many pending sessions one sweep attempts; the rest wait for the next sweep. */
const MAX_ATTEMPTS_PER_SWEEP = 8;
/** The timeout of one DeepSeek or Jev request. */
const HTTP_TIMEOUT_MS = 30_000;
/** The timeout of reading a session's full conversation (starting its worker included). */
const READ_TIMEOUT_MS = 60_000;
/** How many entries are fetched per `AgentConversation.entries` page (the contract's maximum). */
const ENTRIES_PAGE = 100;
/** A guard on pages read for one conversation (at most 12,000 entries). */
const MAX_ENTRY_PAGES = 120;
/** How many characters one user/assistant message keeps. */
const SEGMENT_MAX = 6000;
/** Up to this many characters of transcript go to DeepSeek in one request. */
const SINGLE_CALL_MAX = 100_000;
/** How many characters one chunk of a longer transcript holds for its partial summary. */
const CHUNK_CHARS = 45_000;
/** How many characters a summary keeps in the state file. */
const SUMMARY_MAX = 1200;
/** The one project every unclassified session falls back to (and the reset target). */
const DEFAULT_PROJECT_NAME = "默认";

const CHAT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions";
const JEV_URL = "https://opencode.ai/inference/go/systemone/v1/systemone";
const CHAT_MODEL = "deepseek-v4.1-flash";
const JEV_MODEL = "jev-1.16";
/** OpenCode's edge refuses some default client user agents; this one is accepted. */
const USER_AGENT = "pi/0.9.7";
/** The most characters a generated session title keeps. */
const SESSION_TITLE_MAX = 20;
/** The most characters a generated project name keeps. */
const PROJECT_TITLE_MAX = 20;
/** Names that are stand-ins for a session with no first message yet (the UI's make name). */
const STAND_IN_NAMES = new Set(["", "session", "new session", "新会话", "会话"]);

/** A workspace right below another, as `Workspace.children` lists it. */
type ChildRow = {
	readonly workspace: WorkspaceId;
	readonly kind: string;
	readonly name: string;
	readonly leaf: boolean;
	/** The row summary a present holder sees (`SessionSummary` for a session, with its `main` key). */
	readonly summary: Record<string, unknown> | null;
};

/** A session found while scanning, with the workspace it lives in right now and its main conversation key. */
type SessionEntry = {
	readonly workspace: WorkspaceId;
	parent: WorkspaceId;
	name: string;
	readonly main: ConversationKey;
};

/** One text block of the conversation handed to DeepSeek. */
type Segment = { readonly role: "User" | "Assistant" | "System"; readonly text: string };

/** A loose view of a Durable entry as `AgentConversation.entries` sends it (only what this plugin reads). */
type RawEntry = {
	readonly id?: number;
	readonly kind?: string;
	readonly model?: readonly { readonly role?: string; readonly content?: unknown }[];
	readonly data?: unknown;
};

type ProjectRecord = { readonly name: string; readonly createdAt: string; readonly auto: boolean; readonly scope?: string };
type SummaryRecord = { readonly original: string; readonly title: string; readonly summary: string; readonly at: string };
type ProcessedRecord = {
	readonly original: string;
	readonly title: string;
	readonly summary: string;
	readonly project: string;
	readonly projectName: string;
	readonly previousParent: string;
	readonly moved: boolean;
	readonly choice: string;
	readonly jevChoice?: string;
	readonly finalChoice?: string;
	readonly at: string;
};

/** What `<dataDir>/auto-project/state.json` holds (version 5). */
type State = {
	readonly version: 5;
	defaultProject?: string;
	projects: Record<string, ProjectRecord>;
	/** The first message a session had before any automatic rename (carried over from older state). */
	originals: Record<string, string>;
	/** DeepSeek's title and whole-conversation summary of a session, reused when a later sweep retries Jev or a move. */
	summaries: Record<string, SummaryRecord>;
	processed: Record<string, ProcessedRecord>;
	/** Whether every live session was moved back to Default before this round of classification. */
	resetDone: boolean;
	/** Whether the project-level consolidation (merges, broad names, one-off sessions to Default) ran. */
	consolidated: boolean;
};

/** A project offered to Jev, with the short key its criterion is stored under. */
type ProjectOption = {
	readonly key: string;
	readonly workspace: WorkspaceId;
	readonly name: string;
	readonly scope: string;
	readonly members: readonly { readonly title: string; readonly snippet: string }[];
};

/** What one sweep works with. */
type Sweep = {
	readonly runtime: ServerRuntime;
	readonly ctx: Ctx<PiRoamPrincipal>;
	readonly things: Reference<typeof Things>;
	readonly pi: WorkspaceId;
	readonly dir: string;
	readonly state: State;
	readonly key: string;
	readonly projects: ChildRow[];
	readonly sessions: SessionEntry[];
	readonly defaultProject: ChildRow;
};

export default defineFacet((host) => {
	contribute(host, autoProjectPlugin.id("sweeps"), (self) => {
		const runtime = self.registry(ServerRuntime);
		self.onLive(async (ctx) => {
			await sweepForever(runtime.value, ctx);
		});
	});
});

/** The sweep loop: one pass now, then one every `SWEEP_INTERVAL_MS` until `ctx` aborts. */
async function sweepForever(runtime: ServerRuntime, ctx: Ctx<PiRoamPrincipal>): Promise<void> {
	let warnedNoKey = false;
	await logEvent(runtime, { event: "start", version: 5, dataDir: runtime.dataDir });
	for (;;) {
		if (ctx.abortSignal?.aborted === true) return;
		try {
			const hasKey = await sweepOnce(runtime, ctx, () => {
				if (warnedNoKey) return;
				warnedNoKey = true;
				void logEvent(runtime, { event: "no-api-key" });
				reportError("auto-project: no OpenCode Go API key; sessions wait", new Error("missing key"), ctx);
			});
			if (hasKey) warnedNoKey = false;
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) return;
			reportError("auto-project: sweep failed", error, ctx);
			await logEvent(runtime, { event: "sweep-error", error: errorText(error) });
		}
		try {
			await sleep(SWEEP_INTERVAL_MS, ctx);
		} catch {
			return;
		}
	}
}

/** One sweep: ensure Default, reset all live sessions to Default once, then attempt pending sessions. */
async function sweepOnce(
	runtime: ServerRuntime,
	ctx: Ctx<PiRoamPrincipal>,
	noKey: () => void,
): Promise<boolean> {
	const dir = join(runtime.dataDir, "auto-project");
	const loaded = await loadState(dir);
	const state = loaded.state;
	if (loaded.migrated) {
		await logEvent(runtime, {
			event: "state-migrated",
			toVersion: 5,
			fromVersion: loaded.fromVersion,
		});
	}
	const things = await ctx.get(Things, {});
	const pi = await things.pi({}, ctx);
	const { projects, sessions } = await collectWorkspaces(pi, ctx, runtime);
	let defaultProject = projects.find((row) => row.name === DEFAULT_PROJECT_NAME);
	if (defaultProject === undefined) {
		const { workspace } = await makeWorkspace(
			things,
			Project,
			{
				workspace: pi,
				name: DEFAULT_PROJECT_NAME,
				input: { folder: runtime.home },
				by: { kind: "plugin", plugin: autoProjectPlugin.name },
			},
			ctx,
		);
		defaultProject = {
			workspace,
			kind: Project.name,
			name: DEFAULT_PROJECT_NAME,
			leaf: false,
			summary: null,
		};
		projects.push(defaultProject);
		state.defaultProject = workspace;
		state.projects[workspace] = { name: DEFAULT_PROJECT_NAME, createdAt: new Date().toISOString(), auto: true };
		await saveState(dir, state);
		await logEvent(runtime, { event: "project-created", project: workspace, name: DEFAULT_PROJECT_NAME });
	} else if (state.defaultProject !== defaultProject.workspace) {
		state.defaultProject = defaultProject.workspace;
		await saveState(dir, state);
	}
	// Before the new round of classification, move every live session back into Default (projects stay as empty
	// candidates). A failure keeps resetDone false and the next sweep retries the reset before classifying.
	if (!state.resetDone) {
		let complete = true;
		let moved = 0;
		for (const entry of sessions) {
			if (ctx.abortSignal?.aborted === true) return true;
			const from = entry.parent;
			if (from === defaultProject.workspace) continue;
			try {
				await moveSession(from, entry.workspace, defaultProject.workspace, ctx);
				entry.parent = defaultProject.workspace;
				moved++;
				await logEvent(runtime, {
					event: "reset-moved",
					session: entry.workspace,
					from,
					to: defaultProject.workspace,
					projectName: defaultProject.name,
					name: entry.name,
				});
			} catch (error) {
				if (ctx.abortSignal?.aborted === true) throw error;
				complete = false;
				reportError(`auto-project: reset move of session ${entry.workspace} failed`, error, ctx);
				await logEvent(runtime, {
					event: "reset-move-failed",
					session: entry.workspace,
					from,
					to: defaultProject.workspace,
					error: errorText(error),
				});
			}
		}
		if (!complete) return true;
		state.resetDone = true;
		await saveState(dir, state);
		await logEvent(runtime, {
			event: "reset-done",
			moved,
			sessions: sessions.length,
			defaultProject: defaultProject.workspace,
			defaultName: defaultProject.name,
		});
		// Classify on the next sweep, so the reset is complete and observable before anything is moved out of Default.
		return true;
	}
	const pending = sessions.filter(
		(entry) => state.processed[entry.workspace] === undefined && !isStandIn(entry.name.trim()),
	);
	const allDone = (): boolean =>
		sessions.every(
			(entry) => state.processed[entry.workspace] !== undefined || isStandIn(entry.name.trim()),
		);
	if (pending.length === 0 && (state.consolidated || !allDone())) return true;
	const key = await readApiKey();
	if (key === undefined) {
		noKey();
		return false;
	}
	const sweep: Sweep = { runtime, ctx, things, pi, dir, state, key, projects, sessions, defaultProject };
	let attempts = 0;
	const attempted = new Set<string>();
	for (const entry of pending) {
		if (ctx.abortSignal?.aborted === true) break;
		if (attempted.has(entry.workspace) || isStandIn(entry.name.trim())) continue;
		if (attempts >= MAX_ATTEMPTS_PER_SWEEP) break;
		attempted.add(entry.workspace);
		attempts++;
		try {
			await processSession(sweep, entry);
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			reportError(`auto-project: session ${entry.workspace} failed`, error, ctx);
			await logEvent(runtime, {
				event: "session-error",
				session: entry.workspace,
				name: entry.name,
				error: errorText(error),
			});
		}
	}
	if (!state.consolidated && allDone()) {
		try {
			await consolidateProjects(sweep);
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			reportError("auto-project: project consolidation failed", error, ctx);
			await logEvent(runtime, { event: "consolidation-failed", error: errorText(error) });
		}
	}
	return true;
}

/** Processes one session: read its full conversation, summarize/title with DeepSeek, classify with Jev, move. */
async function processSession(sweep: Sweep, entry: SessionEntry): Promise<void> {
	const { runtime, ctx, state, dir, key } = sweep;
	const session = entry.workspace;
	const currentName = entry.name.trim();
	const original = state.originals[session] ?? currentName;
	let title: string;
	let summary: string;
	const cached = state.summaries[session];
	if (cached !== undefined) {
		title = cached.title;
		summary = cached.summary;
	} else {
		let segments: readonly Segment[] = [];
		let readError: string | undefined;
		try {
			segments = await readConversation(runtime, session, entry.main, ctx);
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			readError = errorText(error);
			await logEvent(runtime, { event: "conversation-failed", session, error: readError });
		}
		const transcript = formatTranscript(segments);
		const generated = await summarizeConversation(original, transcript, segments.length, key, ctx);
		title = generated.title;
		summary = generated.summary;
		if (title !== currentName) {
			await renameSession(session, title, ctx);
			await logEvent(runtime, { event: "renamed", session, from: currentName, title });
		}
		entry.name = title;
		state.originals[session] = original;
		state.summaries[session] = { original, title, summary, at: new Date().toISOString() };
		await saveState(dir, state);
		await logEvent(runtime, {
			event: "summarized",
			session,
			original,
			title,
			summary: clip(summary, 400),
			segments: segments.length,
			transcriptChars: transcript.length,
			chunks: transcript.length > SINGLE_CALL_MAX ? Math.ceil(transcript.length / CHUNK_CHARS) : 1,
			...(readError === undefined ? {} : { readError }),
		});
	}
	const options = projectOptions(sweep);
	const classified = await classify(key, title, original, summary, options, ctx);
	let target: { readonly workspace: WorkspaceId; readonly name: string };
	if (classified.choice === "default") {
		target = { workspace: sweep.defaultProject.workspace, name: sweep.defaultProject.name };
	} else if (classified.choice === "new") {
		target = await newProject(sweep, title, original, summary);
	} else {
		const option = options.find((each) => each.key === classified.choice);
		if (option === undefined) throw new Error(`Jev chose unknown project option ${classified.choice}`);
		target = { workspace: option.workspace, name: option.name };
	}
	const previousParent = entry.parent;
	const moved = target.workspace !== previousParent;
	if (moved) {
		await moveSession(previousParent, session, target.workspace, ctx);
		entry.parent = target.workspace;
	}
	entry.name = title;
	state.processed[session] = {
		original,
		title,
		summary,
		project: target.workspace,
		projectName: target.name,
		previousParent,
		moved,
		choice: classified.choice,
		jevChoice: classified.choice,
		at: new Date().toISOString(),
	};
	await saveState(dir, state);
	await logEvent(runtime, {
		event: "classified",
		session,
		original,
		title,
		summary: clip(summary, 400),
		choice: classified.choice,
		confidence: classified.confidence ?? null,
		project: target.workspace,
		projectName: target.name,
		previousParent,
		moved,
	});
}

/** Scans Pi's children, then walks non-session workspaces (projects and others) to find sessions at any depth. */
async function collectWorkspaces(
	pi: WorkspaceId,
	ctx: Ctx<PiRoamPrincipal>,
	runtime: ServerRuntime,
): Promise<{ readonly projects: ChildRow[]; readonly sessions: SessionEntry[] }> {
	const rootRows = await childrenOf(pi, ctx);
	const projects = rootRows.filter((row) => row.kind === Project.name);
	const sessions: SessionEntry[] = [];
	const seenSessions = new Set<string>();
	const addSession = (row: ChildRow, parent: WorkspaceId): void => {
		if (seenSessions.has(row.workspace)) return;
		seenSessions.add(row.workspace);
		const mainValue = row.summary?.main;
		const mainText = typeof mainValue === "string" ? mainValue : typeof mainValue === "number" ? String(mainValue) : "1";
		// A key from SessionSummary.main (the decimal text of Durable's conversation id); "1" is the main conversation
		// of a session whose row summary has not been written yet.
		const main = mainText as ConversationKey;
		sessions.push({ workspace: row.workspace, parent, name: row.name, main });
	};
	const visited = new Set<string>([pi]);
	let frontier: { readonly row: ChildRow; readonly depth: number }[] = [];
	for (const row of rootRows) {
		if (row.kind === SessionWorkspace.name) addSession(row, pi);
		else frontier.push({ row, depth: 1 });
	}
	while (frontier.length > 0) {
		const next: { readonly row: ChildRow; readonly depth: number }[] = [];
		for (const { row, depth } of frontier) {
			if (visited.has(row.workspace) || depth > 3) continue;
			visited.add(row.workspace);
			let children: readonly ChildRow[];
			try {
				children = await childrenOf(row.workspace, ctx);
			} catch (error) {
				await logEvent(runtime, {
					event: "children-failed",
					workspace: row.workspace,
					error: errorText(error),
				});
				continue;
			}
			for (const child of children) {
				if (child.kind === SessionWorkspace.name) addSession(child, row.workspace);
				else if (!visited.has(child.workspace)) next.push({ row: child, depth: depth + 1 });
			}
		}
		frontier = next;
	}
	return { projects, sessions };
}

/** The projects offered to Jev: name, scope, member titles and short summary snippets. */
function projectOptions(sweep: Sweep): ProjectOption[] {
	const options: ProjectOption[] = [];
	let index = 0;
	for (const project of sweep.projects) {
		if (project.workspace === sweep.defaultProject.workspace) continue;
		const scope = sweep.state.projects[project.workspace]?.scope ?? project.name;
		const members = sweep.sessions
			.filter((entry) => entry.parent === project.workspace && !isStandIn(entry.name.trim()))
			.slice(0, 5)
			.map((entry) => {
				const cached = sweep.state.summaries[entry.workspace];
				const snippet = cached === undefined ? "" : clip(cleanSummary(cached.summary, 90), 70);
				return { title: clip(cleanTitle(entry.name, 34), 34), snippet };
			});
		options.push({ key: `p${index}`, workspace: project.workspace, name: project.name, scope, members });
		index++;
	}
	return options;
}

/** A new project named by DeepSeek (deduplicated by name), made below Pi when no project has that name. */
async function newProject(
	sweep: Sweep,
	title: string,
	original: string,
	summary: string,
): Promise<{ readonly workspace: WorkspaceId; readonly name: string }> {
	const { runtime, ctx, state, dir, key, projects, things, pi } = sweep;
	let name = "";
	try {
		name = await projectTitle(title, original, summary, key, ctx);
	} catch (error) {
		if (ctx.abortSignal?.aborted === true) throw error;
		await logEvent(runtime, { event: "project-title-failed", title, error: errorText(error) });
	}
	if (name === "") name = cleanTitle(title, PROJECT_TITLE_MAX);
	if (name === "") name = "新项目";
	const folded = name.toLocaleLowerCase();
	const existing =
		projects.find((row) => row.kind === Project.name && row.name.trim().toLocaleLowerCase() === folded) ??
		projects.find((row) => row.kind === Project.name && row.name.trim() === name);
	if (existing !== undefined) return { workspace: existing.workspace, name: existing.name };
	const { workspace } = await makeWorkspace(
		things,
		Project,
		{
			workspace: pi,
			name,
			input: { folder: runtime.home },
			by: { kind: "plugin", plugin: autoProjectPlugin.name },
		},
		ctx,
	);
	projects.push({ workspace, kind: Project.name, name, leaf: false, summary: null });
	state.projects[workspace] = { name, createdAt: new Date().toISOString(), auto: true, scope: `围绕「${name}」的延续性工作` };
	await saveState(dir, state);
	await logEvent(runtime, { event: "project-created", project: workspace, name });
	return { workspace, name };
}

/** A project group proposed by the consolidation plan. */
type PlanProject = {
	readonly name: string;
	readonly scope: string;
	readonly sourceProjects: readonly string[];
	readonly sessions: readonly string[];
};

/** The project-level plan DeepSeek proposed over all summaries. */
type ConsolidationPlan = {
	readonly projects: readonly PlanProject[];
	readonly defaultSessions: readonly string[];
};

/** Renames project `project` as the server (Rename's `setName` on its Workspace). */
async function renameProject(project: WorkspaceId, name: string, ctx: Ctx<PiRoamPrincipal>): Promise<void> {
	await renameSession(project, name, ctx);
}

/** Archives project `project` below root `pi` as the server (root's Move tick gives `archiveWorkspace`). */
async function archiveProject(root: WorkspaceId, project: WorkspaceId, ctx: Ctx<PiRoamPrincipal>): Promise<void> {
	const ref = await ctx.get(Workspace, { workspace: root });
	try {
		const move = withTicks(ref, "move");
		if (move === undefined) throw new Error("the server's Move tick is missing at Pi");
		await move.archiveWorkspace({ workspace: project, archived: true }, ctx);
	} finally {
		ref.release();
	}
}

/** Plans and applies the project-level consolidation once every session has a Jev classification. */
async function consolidateProjects(sweep: Sweep): Promise<void> {
	const { runtime, ctx, state, dir, key, projects, sessions, defaultProject } = sweep;
	const autoRows = projects.filter(
		(row) =>
			row.kind === Project.name &&
			row.workspace !== defaultProject.workspace &&
			state.projects[row.workspace]?.auto === true,
	);
	const fixedRows = projects.filter(
		(row) =>
			row.kind === Project.name &&
			row.workspace !== defaultProject.workspace &&
			state.projects[row.workspace]?.auto !== true,
	);
	const fixedIds = new Set<string>(fixedRows.map((row) => row.workspace));
	const eligible = sessions.filter((entry) => !fixedIds.has(entry.parent));
	if (eligible.length === 0) {
		state.consolidated = true;
		await saveState(dir, state);
		await logEvent(runtime, { event: "consolidated", projects: [], default: [], archived: [] });
		return;
	}
	const prompt = consolidationPrompt(sweep, eligible, autoRows, fixedRows);
	const plan = await consolidationPlanFromPrompt(prompt, key, ctx);
	await logEvent(runtime, {
		event: "consolidation-planned",
		projects: plan.projects.map((project) => ({
			name: clip(cleanTitle(project.name, PROJECT_TITLE_MAX), 40),
			scope: clip(cleanSummary(project.scope, 160), 160),
			sources: project.sourceProjects.length,
			sessions: project.sessions.length,
		})),
		defaultSessions: plan.defaultSessions.length,
	});
	await applyConsolidation(sweep, plan, autoRows, eligible, fixedRows);
}

/** The prompt asking DeepSeek for the project-level grouping, broad names and one-off sessions to Default. */
function consolidationPrompt(
	sweep: Sweep,
	eligible: readonly SessionEntry[],
	autoRows: readonly ChildRow[],
	fixedRows: readonly ChildRow[],
): string {
	const { sessions, state, defaultProject } = sweep;
	const projectName = (id: WorkspaceId): string => {
		const row = sweep.projects.find((project) => project.workspace === id);
		return row?.name ?? id;
	};
	const sessionLines = eligible.map((entry) => {
		const cached = state.summaries[entry.workspace];
		const original = state.originals[entry.workspace] ?? cached?.original ?? entry.name;
		const summary = cached?.summary ?? "（无摘要）";
		return (
			`- id: ${entry.workspace}\n` +
			`  标题：${entry.name}\n` +
			`  首条消息：${clip(original, 300)}\n` +
			`  当前项目：${projectName(entry.parent)}\n` +
			`  总结：${clip(summary, 520)}`
		);
	});
	const autoLines = autoRows.map((project) => {
		const scope = state.projects[project.workspace]?.scope ?? project.name;
		const members = sessions
			.filter((entry) => entry.parent === project.workspace && !isStandIn(entry.name.trim()))
			.map((entry) => entry.name)
			.join("；");
		return `- 项目「${project.name}」（${project.workspace}）；概括范围：${scope}；成员：${members === "" ? "（暂无成员）" : members}`;
	});
	const fixedNames = [`默认`, ...fixedRows.map((row) => row.name)];
	return (
		"你是 Pi Roam 的项目规划助手。请根据下面的全部会话摘要和现有项目，按规则重新规划项目分组与项目名称，输出一个 JSON 对象。\n\n" +
		"规则：\n" +
		"1. 先逐个判断会话是否属于一次性/无延续价值：单次闲聊、寒暄、单字确认、空会话、一次性演示或测试/教学小测、纯概念问答、没有明确后续工作或持续目标的内容，必须放进 default（默认项目）；不要为这类内容单独建项目，也不要给它改个名字留在项目里。例如一次性的概念演示、随堂小测必须放 default，不能单独成为项目。\n" +
		"2. 同主题、同主体或同目标的会话尽量合入同一个概括项目，不要一会话一项目；主题重叠的现有项目必须合并成一个更概括的项目。例如同一平台或产品的插件、UI、接入、架构对比、画布与配置等探索类会话，应合并到同一个概括项目里。\n" +
		"3. 项目名称要有概括性、能代表整个项目的所有成员与主题（建议 8-20 个中文字符），不要用单个任务、单个产物或单个会话的窄标题当项目名（例如不要用‘某功能演示’、‘查看某工具并接入界面’、‘用途与UI演示’这类型窄名）。\n" +
		"3b. projects 里的每个项目必须包含至少 2 个同主题/同目标的会话，或包含 1 个但明确有持续后续工作（持续开发/迭代/运维等）的会话；只剩一个一次性会话的项目是违规的，应把会话放进 default 并删除该项目。\n" +
		"4. 固定项目（默认、手动项目）不可改名、合并或删除；其中（除默认外）的会话固定保持不动，不在下面的待分配会话中。\n" +
		"5. 输出必须覆盖下面列出的每一个待分配会话 id，且每个 id 只出现一次：放进某个 projects[].sessions，或放进 default 数组。\n" +
		"6. 现有自动项目可被合并或改名：在 projects[].sourceProjects 里列出要合并/改名进该项目的现有项目名称（或 id）；未列出的空项目会被清理归档。完全新建项目时 sourceProjects 写 []。尽量复用现有项目，不要重复建同名项目。\n" +
		"7. 只输出 JSON，不要解释，不要 markdown 代码块。JSON 结构：\n" +
		`{"projects":[{"name":"概括性项目名(8-20字)","scope":"一句话概括该项目范围","sourceProjects":["现有项目名或id",...],"sessions":["会话id",...]}],"default":["会话id",...]}\n\n` +
		`待分配会话（共 ${eligible.length} 个）：\n${sessionLines.join("\n")}\n\n` +
		`现有自动项目（可合并/改名，共 ${autoRows.length} 个）：\n${autoLines.length === 0 ? "（暂无）" : autoLines.join("\n")}\n\n` +
		`固定项目（不可改名/合并/删除）：${fixedNames.join("、")}\n`
	);
}

/** Reads the consolidation plan JSON, retrying once when DeepSeek did not return a complete object. */
async function consolidationPlanFromPrompt(
	prompt: string,
	key: string,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<ConsolidationPlan> {
	let lastError: unknown;
	for (let attempt = 0; attempt < 2; attempt++) {
		try {
			return parseConsolidationPlan(await chat(prompt, key, ctx));
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			lastError = error;
		}
	}
	throw lastError instanceof Error ? lastError : new Error("DeepSeek returned no usable consolidation plan");
}

/** Parses the plan JSON, tolerating a fenced block or text around it; requires projects/default lists. */
function parseConsolidationPlan(content: string): ConsolidationPlan {
	const text = content.trim();
	if (text === "") throw new Error("DeepSeek returned an empty consolidation plan");
	const candidates: string[] = [];
	const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
	if (fenced?.[1] !== undefined) candidates.push(fenced[1].trim());
	candidates.push(text);
	const first = text.indexOf("{");
	const last = text.lastIndexOf("}");
	if (first >= 0 && last > first) candidates.push(text.slice(first, last + 1));
	for (const candidate of candidates) {
		try {
			const parsed: unknown = JSON.parse(candidate);
			if (parsed === null || typeof parsed !== "object" || Array.isArray(parsed)) continue;
			const object = parsed as Record<string, unknown>;
			const rawProjects = Array.isArray(object.projects) ? object.projects : [];
			const projects: PlanProject[] = [];
			for (const raw of rawProjects) {
				if (raw === null || typeof raw !== "object" || Array.isArray(raw)) continue;
				const item = raw as Record<string, unknown>;
				projects.push({
					name: typeof item.name === "string" ? item.name : "",
					scope: typeof item.scope === "string" ? item.scope : "",
					sourceProjects: stringArray(item.sourceProjects ?? item.sources),
					sessions: stringArray(item.sessions ?? item.sessionIds ?? item.members),
				});
			}
			const defaultSessions = stringArray(object.default ?? object.defaultSessions);
			if (projects.length > 0 || defaultSessions.length > 0) return { projects, defaultSessions };
		} catch {
			// Try another candidate.
		}
	}
	throw new Error("DeepSeek returned no complete consolidation plan JSON");
}

/** A JSON array of non-empty strings. */
function stringArray(value: unknown): string[] {
	if (!Array.isArray(value)) return [];
	return value
		.filter((item): item is string => typeof item === "string")
		.map((item) => item.trim())
		.filter((item) => item !== "");
}

/** Applies the plan: reuse/rename/create projects, move sessions, update state and archive emptied auto projects. */
async function applyConsolidation(
	sweep: Sweep,
	plan: ConsolidationPlan,
	autoRows: ChildRow[],
	eligible: readonly SessionEntry[],
	fixedRows: readonly ChildRow[],
): Promise<void> {
	const { runtime, ctx, state, dir, things, pi, projects, sessions, defaultProject } = sweep;
	const now = (): string => new Date().toISOString();
	const eligibleIds = new Set<string>(eligible.map((entry) => entry.workspace));
	const autoById = new Map<string, ChildRow>();
	const autoByName = new Map<string, ChildRow>();
	for (const row of autoRows) {
		autoById.set(row.workspace, row);
		autoByName.set(row.name.trim().toLocaleLowerCase(), row);
	}
	const bases = new Map<string, { readonly workspace: WorkspaceId; readonly name: string; readonly scope: string }>();
	const usedBase = new Set<string>();
	const usedByName = new Map<string, { readonly workspace: WorkspaceId; readonly name: string; readonly scope: string }>();
	const assigned = new Map<string, { readonly workspace: WorkspaceId; readonly name: string }>();
	for (const planned of plan.projects) {
		const plannedSessionIds = [...new Set(planned.sessions)].filter(
			(id) => eligibleIds.has(id) && !assigned.has(id),
		);
		if (plannedSessionIds.length === 0) continue;
		let finalName = cleanTitle(planned.name, PROJECT_TITLE_MAX);
		if (finalName === "") finalName = "项目";
		const scope = cleanSummary(planned.scope, 240) || finalName;
		const sources: ChildRow[] = [];
		const seenSources = new Set<string>();
		for (const source of planned.sourceProjects) {
			const trimmed = source.trim();
			const row = autoById.get(trimmed) ?? autoByName.get(trimmed.toLocaleLowerCase());
			if (row === undefined || seenSources.has(row.workspace)) continue;
			if (row.workspace === defaultProject.workspace) continue;
			seenSources.add(row.workspace);
			sources.push(row);
		}
		const available = sources.filter((row) => !usedBase.has(row.workspace));
		let base = usedByName.get(finalName.toLocaleLowerCase());
		if (base === undefined && available.length > 0) {
			const keep = available[0]!;
			for (const extra of available.slice(1)) {
				if (extra.workspace !== keep.workspace) {
					// Moved sessions leave it empty; the archive step below removes it after moves.
				}
			}
			const fromName = keep.name;
			if (fromName !== finalName) {
				await renameProject(keep.workspace, finalName, ctx);
				await logEvent(runtime, {
					event: "project-renamed",
					project: keep.workspace,
					from: fromName,
					to: finalName,
					scope,
				});
			}
			const record = state.projects[keep.workspace];
			state.projects[keep.workspace] = {
				name: finalName,
				createdAt: record?.createdAt ?? now(),
				auto: true,
				scope,
			};
			base = { workspace: keep.workspace, name: finalName, scope };
			usedBase.add(keep.workspace);
			bases.set(keep.workspace, base);
			usedByName.set(finalName.toLocaleLowerCase(), base);
			await saveState(dir, state);
		} else if (base === undefined) {
			const same = autoByName.get(finalName.toLocaleLowerCase());
			if (same !== undefined && !usedBase.has(same.workspace)) {
				const record = state.projects[same.workspace];
				state.projects[same.workspace] = {
					name: finalName,
					createdAt: record?.createdAt ?? now(),
					auto: true,
					scope,
				};
				base = { workspace: same.workspace, name: finalName, scope };
				usedBase.add(same.workspace);
				bases.set(same.workspace, base);
				usedByName.set(finalName.toLocaleLowerCase(), base);
				await saveState(dir, state);
			} else {
				const { workspace } = await makeWorkspace(
					things,
					Project,
					{
						workspace: pi,
						name: finalName,
						input: { folder: runtime.home },
						by: { kind: "plugin", plugin: autoProjectPlugin.name },
					},
					ctx,
				);
				const row: ChildRow = { workspace, kind: Project.name, name: finalName, leaf: false, summary: null };
				projects.push(row);
				autoRows.push(row);
				autoById.set(workspace, row);
				autoByName.set(finalName.toLocaleLowerCase(), row);
				state.projects[workspace] = { name: finalName, createdAt: now(), auto: true, scope };
				base = { workspace, name: finalName, scope };
				usedBase.add(workspace);
				bases.set(workspace, base);
				usedByName.set(finalName.toLocaleLowerCase(), base);
				await saveState(dir, state);
				await logEvent(runtime, { event: "project-created", project: workspace, name: finalName, scope });
			}
		}
		if (base === undefined) continue;
		for (const sessionId of plannedSessionIds) {
			assigned.set(sessionId, { workspace: base.workspace, name: base.name });
		}
	}
	for (const sessionId of plan.defaultSessions) {
		if (eligibleIds.has(sessionId) && !assigned.has(sessionId)) {
			assigned.set(sessionId, { workspace: defaultProject.workspace, name: DEFAULT_PROJECT_NAME });
		}
	}
	for (const entry of eligible) {
		if (assigned.has(entry.workspace)) continue;
		const parentBase = bases.get(entry.parent);
		if (parentBase !== undefined) {
			assigned.set(entry.workspace, { workspace: parentBase.workspace, name: parentBase.name });
		} else {
			assigned.set(entry.workspace, { workspace: defaultProject.workspace, name: DEFAULT_PROJECT_NAME });
		}
	}
	for (const entry of eligible) {
		const target = assigned.get(entry.workspace)!;
		const from = entry.parent;
		const moved = from !== target.workspace;
		if (moved) {
			await moveSession(from, entry.workspace, target.workspace, ctx);
			entry.parent = target.workspace;
			await logEvent(runtime, {
				event: "reclassified",
				session: entry.workspace,
				title: entry.name,
				from,
				to: target.workspace,
				projectName: target.name,
				choice: "consolidated",
			});
		}
		const previous = state.processed[entry.workspace];
		if (previous !== undefined) {
			state.processed[entry.workspace] = {
				...previous,
				project: target.workspace,
				projectName: target.name,
				previousParent: from,
				moved,
				finalChoice: "consolidated",
				at: now(),
			};
		}
	}
	await saveState(dir, state);
	const occupied = new Set<string>(sessions.map((entry) => entry.parent));
	const archived: string[] = [];
	for (const row of [...autoRows]) {
		if (row.workspace === defaultProject.workspace) continue;
		if (usedBase.has(row.workspace)) continue;
		if (occupied.has(row.workspace)) continue;
		if (state.projects[row.workspace] === undefined) continue;
		try {
			await archiveProject(pi, row.workspace, ctx);
			delete state.projects[row.workspace];
			archived.push(row.name);
			await logEvent(runtime, { event: "project-archived", project: row.workspace, name: row.name });
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			await logEvent(runtime, {
				event: "project-archive-failed",
				project: row.workspace,
				name: row.name,
				error: errorText(error),
			});
		}
	}
	state.consolidated = true;
	await saveState(dir, state);
	const finalProjects = [...bases.values()].map((base) => ({
		project: base.workspace,
		name: base.name,
		scope: base.scope,
		sessions: sessions.filter((entry) => entry.parent === base.workspace).map((entry) => entry.name),
	}));
	const defaultTitles = sessions
		.filter((entry) => entry.parent === defaultProject.workspace)
		.map((entry) => entry.name);
	const fixedTitles = sessions
		.filter((entry) => !eligibleIds.has(entry.workspace))
		.map((entry) => ({ project: entry.parent, title: entry.name }));
	await logEvent(runtime, {
		event: "consolidated",
		projects: finalProjects,
		default: defaultTitles,
		archived,
		fixed: {
			projects: [DEFAULT_PROJECT_NAME, ...fixedRows.map((row) => row.name)],
			sessions: fixedTitles,
		},
	});
}

/** The workspaces right below `workspace`, as the server sees them: watched for one look, then let go. */
async function childrenOf(workspace: WorkspaceId, ctx: Ctx<PiRoamPrincipal>): Promise<readonly ChildRow[]> {
	const ref = await ctx.get(Workspace, { workspace });
	try {
		const watch = await ref.children.watch(ctx);
		try {
			return watch.value.rows.map((row) => ({
				workspace: row.workspace,
				kind: row.kind,
				name: row.name,
				leaf: row.leaf,
				summary:
					row.presence.kind === "present"
						? ((row.presence.summary ?? null) as Record<string, unknown> | null)
						: null,
			}));
		} finally {
			await watch.stop();
		}
	} finally {
		ref.release();
	}
}

/** Renames session `session` as the server (Rename's `setName`). */
async function renameSession(session: WorkspaceId, name: string, ctx: Ctx<PiRoamPrincipal>): Promise<void> {
	const ref = await ctx.get(Workspace, { workspace: session });
	try {
		const rename = withTicks(ref, "rename");
		if (rename === undefined) throw new Error("the server's Rename tick is missing");
		await rename.setName({ name }, ctx);
	} finally {
		ref.release();
	}
}

/** Moves session `session` from right below `from` to right below `to`, through `from`'s Move tick. */
async function moveSession(
	from: WorkspaceId,
	session: WorkspaceId,
	to: WorkspaceId,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<void> {
	const ref = await ctx.get(Workspace, { workspace: from });
	try {
		const move = withTicks(ref, "move");
		if (move === undefined) throw new Error("the server's Move tick is missing at the session's parent");
		await move.moveWorkspace({ workspace: session, to }, ctx);
	} finally {
		ref.release();
	}
}

/**
 * Reads every entry of session `session`'s main conversation (ascending, 100 per page up to `MAX_ENTRY_PAGES`) as
 * user and assistant text segments. Tool results, thinking and tool calls are left out; each message is clipped.
 */
async function readConversation(
	runtime: ServerRuntime,
	session: WorkspaceId,
	main: ConversationKey,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<readonly Segment[]> {
	const scope = withCancel(ctx);
	const timer = setTimeout(() => scope.cancel(new Error("reading the conversation timed out")), READ_TIMEOUT_MS);
	try {
		return await runtime.host.root(async (root) => {
			const conversation = await root.get(AgentConversation, {
				session: sessionOf(session),
				conversation: main,
			});
			try {
				const readable = withTicks(conversation, "read");
				if (readable === undefined) throw new Error("the server's Read tick is missing");
				const segments: Segment[] = [];
				let minEntry: number | undefined;
				for (let pageIndex = 0; pageIndex < MAX_ENTRY_PAGES; pageIndex++) {
					// Cast: EntryId is a branded number; this value is the last entry's id plus one.
					const query = {
						order: "ascending" as const,
						limit: ENTRIES_PAGE,
						...(minEntry === undefined ? {} : { minEntry: minEntry as never }),
					};
					const page = await readable.entries(query, root);
					const items = page.items as readonly RawEntry[];
					let lastId = 0;
					for (const item of items) {
						collectEntrySegments(item, segments);
						if (typeof item.id === "number" && item.id > lastId) lastId = item.id;
					}
					if (!page.more || items.length === 0 || lastId === 0) break;
					minEntry = lastId + 1;
				}
				return segments;
			} finally {
				conversation.release();
			}
		}, scope.context);
	} finally {
		clearTimeout(timer);
	}
}

/** Adds the user/assistant text segments of Durable entry `entry` to `segments`. */
function collectEntrySegments(entry: RawEntry, segments: Segment[]): void {
	const kind = entry.kind ?? "";
	if (kind === ChatEntry.kind) {
		const said = readField(entry.data, "said");
		if (typeof said === "string") pushSegment(segments, "User", said);
		return;
	}
	if (kind === "pi.tool-result" || kind === "pi.system" || kind === "pi.compaction" || kind === "pi.reset") return;
	const model = entry.model;
	if (!Array.isArray(model) || model.length === 0) return;
	const author = inputAuthor({ kind, data: entry.data });
	if (author !== undefined) {
		const first = model.find((message) => message?.role === "user");
		const content = first?.content;
		if (Array.isArray(content)) {
			// The input's message starts with the sender block, then the said text, then mention expansions at its end
			// (`saidParts` cuts both by position; entries written by another plugin pass whole).
			const parts = saidParts(
				content as readonly { readonly type?: string; readonly text?: string }[],
				{ kind, data: entry.data },
			);
			pushSegment(segments, "User", contentText(parts));
		} else {
			pushSegment(segments, "User", contentText(content));
		}
		return;
	}
	for (const message of model) {
		if (message?.role === "assistant") {
			pushSegment(segments, "Assistant", contentText(message.content));
		} else if (message?.role === "user") {
			pushSegment(segments, "User", contentText(message.content));
		}
	}
}

/** A field of a JSON object value, or `undefined`. */
function readField(value: unknown, key: string): unknown {
	if (value === null || typeof value !== "object") return undefined;
	return (value as Record<string, unknown>)[key];
}

/** The text parts of a message content (a string or a list of parts): non-text parts (images, thinking, calls) dropped. */
function contentText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const part of content) {
		if (part === null || typeof part !== "object") continue;
		if ((part as { type?: unknown }).type !== "text") continue;
		const text = (part as { text?: unknown }).text;
		if (typeof text === "string" && text.trim() !== "") parts.push(text);
	}
	return parts.join("\n");
}

/** Adds one clipped segment unless its text is blank. */
function pushSegment(segments: Segment[], role: Segment["role"], text: string): void {
	const cleaned = text.replace(/\u0000/g, "").trim();
	if (cleaned === "") return;
	segments.push({ role, text: clipMiddle(cleaned, SEGMENT_MAX) });
}

/** The conversation as labeled blocks in time order. */
function formatTranscript(segments: readonly Segment[]): string {
	return segments.map((segment) => `【${segment.role}】\n${segment.text}`).join("\n\n");
}

/** DeepSeek's title and whole-conversation summary, chunking the transcript when it is longer than one request. */
async function summarizeConversation(
	original: string,
	transcript: string,
	segmentCount: number,
	key: string,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<{ readonly title: string; readonly summary: string }> {
	if (segmentCount === 0 || transcript.trim() === "") {
		const prompt = summaryPrompt(
			`会话名（首条消息或当前标题）：${clip(original, 500)}\n\n` +
				"（没有读取到会话消息文本；请只根据会话名谨慎概括，不要编造细节；summary 里说明内容不可读。）",
		);
		return summaryFromPrompt(prompt, key, ctx);
	}
	if (transcript.length <= SINGLE_CALL_MAX) {
		const prompt = summaryPrompt(
			`会话名（首条消息或当前标题）：${clip(original, 500)}\n\n` +
				`整段会话记录（共 ${segmentCount} 段消息，按时间顺序）：\n${transcript}`,
		);
		return summaryFromPrompt(prompt, key, ctx);
	}
	const textChunks = splitTextChunks(transcript, CHUNK_CHARS);
	const partials: string[] = [];
	for (let index = 0; index < textChunks.length; index++) {
		const response = await chat(chunkPrompt(index + 1, textChunks.length, textChunks[index]!), key, ctx);
		partials.push(`【第 ${index + 1}/${textChunks.length} 段摘要】\n${cleanSummary(response, 600)}`);
	}
	const prompt = summaryPrompt(
		`会话名（首条消息或当前标题）：${clip(original, 500)}\n\n` +
			`整段会话很长（共 ${segmentCount} 段消息，分 ${textChunks.length} 段分别读取），下面是覆盖整段会话的分段摘要：\n\n` +
			partials.join("\n\n"),
	);
	return summaryFromPrompt(prompt, key, ctx);
}

/** Asks DeepSeek for one `{title, summary}` and parses it, retrying once when the answer is not complete JSON. */
async function summaryFromPrompt(
	prompt: string,
	key: string,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<{ readonly title: string; readonly summary: string }> {
	let lastError: unknown;
	for (let attempt = 0; attempt < 2; attempt++) {
		try {
			return parseSummary(await chat(prompt, key, ctx));
		} catch (error) {
			if (ctx.abortSignal?.aborted === true) throw error;
			lastError = error;
		}
	}
	throw lastError instanceof Error ? lastError : new Error('DeepSeek returned no usable summary');
}

/** Splits `text` into chunks of at most `max` characters, preferring paragraph breaks. */
function splitTextChunks(text: string, max: number): string[] {
	const chunks: string[] = [];
	let start = 0;
	while (start < text.length) {
		let end = Math.min(start + max, text.length);
		if (end < text.length) {
			const newline = text.lastIndexOf("\n\n", end);
			if (newline > start + Math.floor(max * 0.5)) end = newline;
		}
		chunks.push(text.slice(start, end));
		start = end;
	}
	return chunks;
}

/** The prompt asking for one JSON `{title, summary}` from the given conversation material. */
function summaryPrompt(material: string): string {
	return (
		"你是 Pi Roam 的会话整理助手。请通读下面的会话材料（按时间顺序，包含 User 与 Assistant 的文本），" +
		"输出一个 JSON 对象：" +
		'{"title":"不超过20个字符的中文标题","summary":"150-300字的中文会话摘要"}。\n' +
		"要求：\n" +
		"- summary 像会话摘要一样，覆盖整段会话：目标/讨论主题、关键结论、决策、当前状态、未决问题；" +
		"必须基于整段会话的全部内容，不要只看最后几条，不要只看标题，不要编造。\n" +
		"- title 简洁具体、不超过 20 个字符、不加引号、不要标点结尾。\n" +
		"- 只输出 JSON，不要解释，不要 markdown 代码块。\n\n" +
		material
	);
}

/** The prompt asking for a plain-text partial summary of one chunk. */
function chunkPrompt(index: number, count: number, chunk: string): string {
	return (
		`你是会话整理助手。下面是同一个会话的分段记录（第 ${index}/${count} 段，按时间顺序）。` +
		"请提炼这一段中用户与助手的关键内容：讨论主题、用户目标、重要结论或决策、当前状态与未决问题。" +
		"用中文写 150-250 字，只输出纯文本摘要，不要 JSON，不要标题，不要解释。\n\n" +
		chunk
	);
}

/** A new project's generalized name from DeepSeek, low reasoning (8-20 characters, not a single-task title). */
async function projectTitle(
	title: string,
	original: string,
	summary: string,
	key: string,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<string> {
	const prompt =
		"你是 Pi Roam 的项目命名助手。请根据会话标题、首条消息和整段会话总结，为这个会话新建的项目起一个概括性中文名称：" +
		"8-20 个字符，名称要能代表整个项目并有延展性，不要用单个任务、单个产物或单个会话的窄标题；" +
		"不要引号，不要解释，不要标点结尾。只输出 JSON：{\"title\":\"...\"}。\n\n会话标题：" +
		clip(title, 120) +
		"\n首条消息：" +
		clip(original, 600) +
		"\n会话总结：" +
		clip(summary, 800);
	const content = await chat(prompt, key, ctx);
	const name = extractTitle(content, PROJECT_TITLE_MAX);
	if (name === "") throw new Error("DeepSeek returned no parsable project name");
	return name;
}

/** One DeepSeek chat completion on OpenCode Go. */
async function chat(prompt: string, key: string, ctx: Ctx<PiRoamPrincipal>): Promise<string> {
	const body = {
		model: CHAT_MODEL,
		messages: [{ role: "user", content: prompt }],
		reasoning_effort: "low",
		max_tokens: 2500,
	};
	const data = (await postJson(
		CHAT_URL,
		body,
		{ Authorization: `Bearer ${key}`, "x-opencode-session": randomUUID() },
		ctx,
	)) as { choices?: { message?: { content?: unknown } }[] };
	const content = data?.choices?.[0]?.message?.content;
	if (typeof content !== "string" || content.trim() === "") throw new Error("DeepSeek returned no content");
	return content;
}

/** Asks Jev which project this session belongs to (`default`, `pN` or `new`), under the three classification rules. */
async function classify(
	key: string,
	title: string,
	original: string,
	summary: string,
	options: readonly ProjectOption[],
	ctx: Ctx<PiRoamPrincipal>,
): Promise<{ readonly choice: string; readonly confidence: number | undefined }> {
	const criteria: Record<string, string> = {
		default:
			"默认：一次性闲聊、寒暄、单字确认、一次性测试、空会话，或没有延续价值、没有明确独立主题的会话；不要为了‘有点潜力’就新建项目",
	};
	for (const option of options) {
		const members =
			option.members.length === 0
				? "（暂无成员）"
				: option.members
						.map((member) => `${member.title}${member.snippet === "" ? "" : `（${member.snippet}）`}`)
						.join("；");
		criteria[option.key] = clip(
			`项目「${option.name}」；概括范围：${option.scope}；现有成员：${members}`,
			600,
		);
	}
	criteria.new =
		"新建项目：仅当会话主题明确、有延续价值、可成为一个独立项目（不是一次性测试/闲聊/单字确认），" +
		"且现有项目主题/主体/目标都不贴切时才选择；同主题、同主体或同目标的会话应尽量合入已有项目，不要一会话一项目";
	const instructions =
		"请按以下规则把会话归到最合适的项目：" +
		"1) 单次闲聊、一次性测试、寒暄、单字确认、空会话、没有延续价值或独立主题的会话 → 选择 default；" +
		"2) 同主题、同主体或同目标的会话尽量合入同一个概括项目，不要一会话一项目；" +
		"3) 只有会话有明确延续价值、且现有项目都不贴切时才选择 new；否则选择最合适的已有项目或 default。" +
		"default 始终是可选候选。";
	const lines = [
		`会话标题：${title}`,
		`原始首条消息：${clip(original, 800)}`,
		`整段会话总结：${clip(summary, 1200)}`,
		"现有项目：",
		`- default：默认项目「${DEFAULT_PROJECT_NAME}」（一次性闲聊/测试/空会话/无延续价值或独立主题）`,
		...options.map((option) => {
			const members =
				option.members.length === 0
					? "（暂无成员）"
					: option.members.map((member) => `${member.title}${member.snippet === "" ? "" : `（${clip(member.snippet, 50)}）`}`).join("；");
			return `- ${option.key}：项目「${option.name}」；概括范围：${option.scope}；现有成员：${members}`;
		}),
		"- new：新建项目（仅当有延续价值且现有项目都不贴切时）",
	];
	const body = {
		model: JEV_MODEL,
		state: lines.join("\n"),
		questions: { project: { type: "choice", instructions, criteria } },
	};
	const data = (await postJson(JEV_URL, body, { Authorization: `Bearer ${key}` }, ctx)) as {
		answers?: { project?: { choice?: unknown; confidence?: unknown; probabilities?: Record<string, unknown> } };
	};
	const answer = data?.answers?.project;
	const keys = Object.keys(criteria);
	let choice = typeof answer?.choice === "string" ? answer.choice : "";
	if (!keys.includes(choice)) {
		const probabilities = answer?.probabilities;
		if (probabilities !== null && typeof probabilities === "object") {
			let bestKey = "";
			let best = -1;
			for (const candidate of keys) {
				const value = probabilities[candidate];
				if (typeof value === "number" && value > best) {
					best = value;
					bestKey = candidate;
				}
			}
			choice = bestKey;
		}
	}
	if (!keys.includes(choice)) throw new Error("Jev returned no usable project choice");
	const confidence = typeof answer?.confidence === "number" ? answer.confidence : undefined;
	return { choice, confidence };
}

/** One JSON POST with a timeout and `ctx`'s abort; refuses non-2xx and non-JSON bodies. */
async function postJson(
	url: string,
	body: unknown,
	headers: Record<string, string>,
	ctx: Ctx<PiRoamPrincipal>,
): Promise<unknown> {
	const timeout = AbortSignal.timeout(HTTP_TIMEOUT_MS);
	const signal = ctx.abortSignal === undefined ? timeout : AbortSignal.any([ctx.abortSignal, timeout]);
	const response = await fetch(url, {
		method: "POST",
		headers: {
			"Content-Type": "application/json",
			"User-Agent": USER_AGENT,
			...headers,
		},
		body: JSON.stringify(body),
		signal,
	});
	const text = await response.text();
	if (!response.ok) {
		throw new Error(`HTTP ${response.status} from ${new URL(url).host}: ${clip(text, 300)}`);
	}
	try {
		return JSON.parse(text);
	} catch {
		throw new Error(`response was not JSON: ${clip(text, 200)}`);
	}
}

/**
 * The OpenCode Go API key (used for both DeepSeek and Jev): from `OPENCODE_GO_API_KEY`, then from Pi's
 * `auth.json` (`opencode-go` entry) or a plain key file in the home folder; never logged.
 */
async function readApiKey(): Promise<string | undefined> {
	const fromEnv = process.env.OPENCODE_GO_API_KEY?.trim();
	if (fromEnv !== undefined && fromEnv !== "") return fromEnv;
	const authPaths = [join(homedir(), ".pi/agent/auth.json")];
	for (const path of new Set(authPaths)) {
		try {
			const parsed = JSON.parse(await readFile(path, "utf8")) as Record<string, unknown>;
			const entry = parsed["opencode-go"];
			if (entry !== null && typeof entry === "object") {
				const key = (entry as Record<string, unknown>).key;
				if (typeof key === "string" && key.trim() !== "") return key.trim();
			}
		} catch {
			// Try the next place.
		}
	}
	const keyPaths = [
		join(homedir(), ".pots/secrets/opencode-go.key"),
		join(homedir(), ".pi/secrets/opencode-go.key"),
		join(homedir(), ".opencode-go.key"),
	];
	for (const path of new Set(keyPaths)) {
		try {
			const key = (await readFile(path, "utf8")).trim();
			if (key !== "") return key;
		} catch {
			// No key there.
		}
	}
	return undefined;
}

/** The complete `{"title":...,"summary":...}` object DeepSeek answered; a cut-off or summary-less answer is refused. */
function parseSummary(content: string): { readonly title: string; readonly summary: string } {
	const text = content.trim();
	if (text === '') throw new Error('DeepSeek returned an empty summary');
	const candidates: string[] = [];
	const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
	if (fenced?.[1] !== undefined) candidates.push(fenced[1].trim());
	candidates.push(text);
	const first = text.indexOf('{');
	const last = text.lastIndexOf('}');
	if (first >= 0 && last > first) candidates.push(text.slice(first, last + 1));
	for (const candidate of candidates) {
		try {
			const parsed: unknown = JSON.parse(candidate);
			if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) continue;
			const object = parsed as Record<string, unknown>;
			const rawTitle = typeof object.title === 'string' ? object.title : typeof object.name === 'string' ? object.name : '';
			const rawSummary = typeof object.summary === 'string' ? object.summary : '';
			const title = cleanTitle(rawTitle, SESSION_TITLE_MAX);
			const summary = cleanSummary(rawSummary, SUMMARY_MAX);
			if (Array.from(summary).length < 40) continue;
			return { title: title === '' ? cleanTitle(summary, SESSION_TITLE_MAX) || '会话' : title, summary };
		} catch {
			// Try another candidate.
		}
	}
	throw new Error('DeepSeek returned no complete title/summary JSON');
}

/** The title inside a model's plain answer (`{"title":...}`, a fenced JSON block, or a plain line). */
function extractTitle(content: string, maxChars: number): string {
	const text = content.trim();
	if (text === "") return "";
	const candidates: string[] = [];
	const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
	if (fenced?.[1] !== undefined) candidates.push(fenced[1].trim());
	candidates.push(text);
	const first = text.indexOf("{");
	const last = text.lastIndexOf("}");
	if (first >= 0 && last > first) candidates.push(text.slice(first, last + 1));
	for (const candidate of candidates) {
		try {
			const parsed: unknown = JSON.parse(candidate);
			if (parsed !== null && typeof parsed === "object" && !Array.isArray(parsed)) {
				const object = parsed as Record<string, unknown>;
				for (const field of ["title", "name"]) {
					const value = object[field];
					if (typeof value === "string") {
						const title = cleanTitle(value, maxChars);
						if (title !== "") return title;
					}
				}
			}
		} catch {
			// Try the next candidate form.
		}
	}
	const quoted = text.match(/["']?(?:title|name)["']?\s*[:：]\s*["“]([^"”\n]+)["”]/i);
	if (quoted?.[1] !== undefined) {
		const title = cleanTitle(quoted[1], maxChars);
		if (title !== "") return title;
	}
	for (const line of text.split(/\r?\n/)) {
		let value = line.trim();
		if (value === "" || value.startsWith("{") || value.startsWith("[") || value.startsWith("```")) continue;
		value = value.replace(/^(?:标题|项目名称|项目标题|会话标题|title|name)\s*[:：]\s*/i, "");
		const title = cleanTitle(value, maxChars);
		if (title !== "") return title;
	}
	return "";
}

/** Whether `name` is a stand-in for a session with no first message yet. */
function isStandIn(name: string): boolean {
	return STAND_IN_NAMES.has(name.trim().toLocaleLowerCase());
}

/** A title with control characters, wrapping quotes and trailing punctuation cleared and cut to `maxChars`. */
function cleanTitle(raw: string, maxChars: number): string {
	let text = raw.replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/\s+/g, " ").trim();
	text = text.replace(/^[\s"'“”‘’`*]+/u, "").replace(/[\s"'“”‘’`*]+$/u, "").trim();
	text = text.replace(/[。.!！?？:：;；,，]+$/u, "").trim();
	const chars = Array.from(text);
	if (chars.length > maxChars) text = chars.slice(0, maxChars).join("").trim();
	return text;
}

/** A summary's whitespace cleaned and cut to `maxChars`. */
function cleanSummary(raw: string, maxChars: number): string {
	let text = raw.replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/[ \t]+/g, " ").trim();
	const chars = Array.from(text);
	if (chars.length > maxChars) text = chars.slice(0, maxChars).join("").trim();
	return text;
}

/** The first `max` characters of `text`, never inside a surrogate pair. */
function clip(text: string, max: number): string {
	const chars = Array.from(text);
	return chars.length <= max ? text : chars.slice(0, max).join("");
}

/** `text` within `max` characters, keeping its start and end when it is longer. */
function clipMiddle(text: string, max: number): string {
	const chars = Array.from(text);
	if (chars.length <= max) return text;
	const head = Math.floor(max * 0.4);
	const tail = Math.max(1, max - head - 5);
	return `${chars.slice(0, head).join("")}\n…\n${chars.slice(chars.length - tail).join("")}`;
}

/** `error` as one short line for the log. */
function errorText(error: unknown): string {
	if (error instanceof Error) return `${error.name}: ${error.message}`.slice(0, 500);
	return String(error).slice(0, 500);
}

/** What loading the state found: its value, whether an older version was migrated, and from which version. */
type LoadedState = {
	readonly state: State;
	readonly migrated: boolean;
	readonly fromVersion: number | null;
};

/**
 * Reads the state file: version 4 as is; an older version is backed up to `state.v<from>.bak.json` and replaced by a
 * fresh version 4 that keeps the project records and the first messages known, with summaries/processed cleared and
 * `resetDone` false so every live session is reset to Default and processed again.
 */
async function loadState(dir: string): Promise<LoadedState> {
	const path = join(dir, "state.json");
	let raw: string | undefined;
	try {
		raw = await readFile(path, "utf8");
	} catch {
		raw = undefined;
	}
	if (raw !== undefined) {
		try {
			const parsed = JSON.parse(raw) as Record<string, unknown> | null;
			if (parsed !== null && typeof parsed === "object" && parsed.version === 5) {
				return {
					state: {
						version: 5,
						...(typeof parsed.defaultProject === "string" ? { defaultProject: parsed.defaultProject } : {}),
						projects: records(parsed.projects),
						originals: strings(parsed.originals),
						summaries: records(parsed.summaries),
						processed: records(parsed.processed),
						resetDone: parsed.resetDone === true,
						consolidated: parsed.consolidated === true,
					},
					migrated: false,
					fromVersion: null,
				};
			}
			if (parsed !== null && typeof parsed === "object") {
				const fromVersion = typeof parsed.version === "number" ? parsed.version : 1;
				await mkdir(dir, { recursive: true });
				const backup = "state.v" + fromVersion + ".bak.json";
				try {
					await writeFile(join(dir, backup), raw, { encoding: "utf8", flag: "wx" });
				} catch {
					// A backup from an earlier try is already there.
				}
				const originals = originalsOf(parsed);
				const state: State = {
					version: 5,
					...(typeof parsed.defaultProject === "string" ? { defaultProject: parsed.defaultProject } : {}),
					projects: records(parsed.projects),
					originals,
					summaries: records(parsed.summaries),
					processed: {},
					resetDone: false,
					consolidated: false,
				};
				await saveState(dir, state);
				return { state, migrated: true, fromVersion };
			}
		} catch {
			// Unreadable state: start fresh below.
		}
	}
	return {
		state: {
			version: 5,
			projects: {},
			originals: {},
			summaries: {},
			processed: {},
			resetDone: false,
			consolidated: false,
		},
		migrated: false,
		fromVersion: null,
	};
}

/** The original first messages an older state file knew (`originals`, `renamed`, `summaries` or `processed`). */
function originalsOf(parsed: Record<string, unknown>): Record<string, string> {
	const originals = strings(parsed.originals);
	const candidates = ["renamed", "summaries", "processed"];
	for (const field of candidates) {
		const source = parsed[field];
		if (source === null || typeof source !== "object" || Array.isArray(source)) continue;
		for (const [id, record] of Object.entries(source as Record<string, unknown>)) {
			if (originals[id] !== undefined || record === null || typeof record !== "object") continue;
			const original = (record as Record<string, unknown>).original;
			if (typeof original === "string") originals[id] = original;
		}
	}
	return originals;
}

/** A plain object of records, dropping anything else a tampered file may hold. */
function records<T>(value: unknown): Record<string, T> {
	if (value === null || typeof value !== "object" || Array.isArray(value)) return {};
	const kept: Record<string, T> = {};
	for (const [key, record] of Object.entries(value as Record<string, unknown>)) {
		if (record !== null && typeof record === "object" && !Array.isArray(record)) kept[key] = record as T;
	}
	return kept;
}

/** A plain object of strings, dropping anything else. */
function strings(value: unknown): Record<string, string> {
	if (value === null || typeof value !== "object" || Array.isArray(value)) return {};
	const kept: Record<string, string> = {};
	for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
		if (typeof item === "string") kept[key] = item;
	}
	return kept;
}

/** Writes the state file atomically (temporary file, then rename). */
async function saveState(dir: string, state: State): Promise<void> {
	await mkdir(dir, { recursive: true });
	const path = join(dir, "state.json");
	const temporary = `${path}.${process.pid}.${Date.now()}.tmp`;
	await writeFile(temporary, JSON.stringify(state, null, 2), "utf8");
	await rename(temporary, path);
}

/** Appends one event to `<dataDir>/auto-project/log.jsonl`; logging never throws. */
async function logEvent(runtime: ServerRuntime, event: Record<string, unknown>): Promise<void> {
	try {
		const dir = join(runtime.dataDir, "auto-project");
		await mkdir(dir, { recursive: true });
		await appendFile(
			join(dir, "log.jsonl"),
			`${JSON.stringify({ t: new Date().toISOString(), ...event })}\n`,
			"utf8",
		);
	} catch {
		// A log that cannot be written must not stop the sweep.
	}
}
