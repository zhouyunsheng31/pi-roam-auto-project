# Auto Project

A [Pi Roam](https://pi.dev) plugin that keeps your sessions tidy: it names each session after its conversation, files
it into the right project, and keeps a **Default** project for one-off chats.

It uses two models on OpenCode Go:

- **DeepSeek** (`deepseek-v4.1-flash`, low reasoning) writes a short title (≤20 characters) and a 150–300 character
  whole-conversation summary for every session, and later reviews all projects to merge overlapping ones and give them
  broad, project-level names.
- **Jev** (`jev-1.16`, TypeSafe System One) picks the project a session belongs to: an existing project, the Default
  project, or a new one.

## What it does

- Ensures a project called **默认** (Default) exists right below Pi's root (created in the server's home folder if
  missing).
- Scans Pi's root and the workspaces below it (projects and other places) for every session, on a loop.
- On a fresh state (version 5), first moves every live session (from any project or workspace) back into **默认**,
  keeping the other projects as empty candidates, then reuses the cached whole-conversation summaries to classify
  every session again.
- Reads each session's full main conversation through `AgentConversation` (every page of entries: user and assistant
  text, tool output left out), then asks DeepSeek on OpenCode Go for a short title (≤20 characters) and a 150–300
  character whole-conversation summary (chunked when very long); the session is renamed with the server's Rename.
- Asks Jev to choose an existing project, the Default project, or a new project under three rules: one-off
  chat/tests/empty sessions go to Default; same topic/subject/goal sessions merge into one general project; project
  names describe the whole project rather than one task. Project candidates include name, scope, member titles and
  short summary snippets.
- After every session is classified, a DeepSeek low planning pass over all summaries merges overlapping projects,
  renames them to general 8–20 character names, moves one-off sessions back to Default when needed, and archives
  emptied auto-created projects. Manual projects (projects you created by hand) and Default are never renamed, merged
  or removed, and the sessions in manual projects stay where they are.
- Moves each session into its chosen project with the server's Move when its parent differs, recording summaries,
  processed sessions and created projects in `<dataDir>/auto-project/state.json` (version 5; older state is backed up
  to `state.v4.bak.json` first, preserving cached summaries). Actions and errors go to
  `<dataDir>/auto-project/log.jsonl`.

A failure of DeepSeek, Jev or a move leaves that session for the next sweep and never stops the loop.

## Requirements

- Pi Roam 1.11 or later (Node.js 26 series), with the built-in `pi.coding`, `pi.harness`, `pi.transcript` and
  `pi.sessions` plugins.
- An OpenCode Go API key. It is read (in order) from:
  1. the `OPENCODE_GO_API_KEY` environment variable,
  2. `~/.pi/agent/auth.json`, entry `opencode-go` (`{ "key": "..." }`),
  3. `~/.pots/secrets/opencode-go.key`, `~/.pi/secrets/opencode-go.key` or `~/.opencode-go.key` (plain text).

  The key is only sent as a bearer token to `opencode.ai` and is never logged.

## Install

From this folder (owner access to Pi Roam is required):

```sh
pi-roam plugin install .
```

Or open Pi Roam → Plugins → Install from folder, pick this folder, review the requested permissions and apply.

## How it works

- A facet (`auto.project.sweeps`) starts one background loop on the server. It runs a sweep when the last one ended
  (at most one sweep every 10 seconds) and attempts at most 8 pending sessions per sweep, so a large backlog is worked
  through gradually.
- Sessions whose title is still a stand-in (`session`, `new session`, `新会话`, …) wait until they have a first user
  message.
- The plugin talks to Pi only through the public plugin API (`pi-roam/v1`, `pi-roam/v1/server`, `pi-roam/v1/sessions`,
  `pi-roam/v1/coding`, `pi-roam/v1/harness`): it lists workspaces with `Workspace.children`, reads conversations with
  `AgentConversation.entries`, renames with the Rename contribution, moves with the Move contribution and archives
  emptied projects. It adds no UI and no tools of its own.

## State and logs

Both live in the server's data directory, under `auto-project/`:

- `state.json` — cached summaries and originals per session, processed sessions, known projects and the state version.
  Delete it to re-classify everything from scratch (on the next sweep every live session is first returned to Default).
- `log.jsonl` — one JSON object per event (start, summarize, classify, consolidate, rename, move, errors).

## Development

```sh
npm run check    # pi-roam plugin check .
```

The plugin is a single server module, `server.ts`, plus the maker `plugin.ts`, `plugin.json` and `package.json`.

## License

MIT — see [LICENSE](LICENSE).
