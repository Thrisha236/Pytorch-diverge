# Claude Code capability inventory

Checked on 2026-11-10 during Phase 0, from inside the session itself. Nothing was installed,
configured or enabled to produce this list; it records what was observed.

Status labels: **AVAILABLE**, **AVAILABLE_AFTER_CONFIGURATION** (works only once the owner sets
something up), **NOT_AVAILABLE**, **EXPERIMENTAL**.

## Environment

| Item | Observed |
|---|---|
| Where the session runs | Claude desktop app (Code tab), not a terminal |
| Claude Code CLI version | **Unknown.** The `claude` command is not on PATH, so no version could be read |
| Model | Claude Sonnet 5.5 (`claude-sonnet-5-5`) |
| OS / shells | Windows 11; Git Bash (primary for scripts) and PowerShell 5.1 |
| Python | 3.12.10; project `.venv` has ruff 0.17.3 and mypy (run it as `python -m mypy`; invoking `.venv/Scripts/mypy` from Git Bash returned "Permission denied" once) |
| PyTorch | 2.15.0+cpu in the project `.venv`; no GPU on this machine |
| Git | Available. 8 commits, `main` tracks `origin/main`; pushing worked with cached credentials |

## The 11 requested checks

| # | Capability | Status | Detail |
|---|---|---|---|
| 1 | Claude Code version | NOT_AVAILABLE | CLI not installed on PATH; version cannot be read from this session |
| 2 | Built-in tools and permissions | AVAILABLE | Read, Write, Edit, Glob, Grep, Bash, PowerShell, Agent, Skill, ToolSearch, AskUserQuestion, Artifact, SendUserFile, NotebookEdit, background Bash and Monitor, scheduled tasks. Calls run behind the owner's permission mode; an automatic classifier blocked a force-push earlier in this project, so risky Git actions need explicit approval |
| 3 | Subagents | AVAILABLE | Built-in types: `Plan`, `Explore`, `general-purpose`, `claude`, `claude-code-guide`, `statusline-setup`, `web-fetch`. Project-defined subagents (`.claude/agents/`): none exist yet, **AVAILABLE_AFTER_CONFIGURATION** |
| 4 | Skills | AVAILABLE (account) / NONE (project) | No project skills (`.claude/skills/` does not exist) and none in `~/.claude`. Account skills enabled: docs, google-workspace, computer-use, chrome-browser, built-in-browser, deep-research, import-memory, morning, skill-creator, xlsx, pptx, pdf, docx. Session skills: code-review, claude-api. Project skills proposed in the roadmap are AVAILABLE_AFTER_CONFIGURATION |
| 5 | Hooks | NOT_AVAILABLE (none configured) | `~/.claude/settings.json` contains only `agentPushNotifEnabled`; no project settings file. Adding project hooks is AVAILABLE_AFTER_CONFIGURATION and needs the owner's permission |
| 6 | Plugins | NOT_AVAILABLE (none enabled) | The account's plugin list is empty. A plugin cache directory exists but no installed plugin was found. Installing one is AVAILABLE_AFTER_CONFIGURATION |
| 7 | MCP servers | AVAILABLE (3 connected) | Connected: Claude Docs (8 tools), Google Drive (11 tools), scheduled-tasks (6 tools). Also present: built-in browser pane, Claude in Chrome (connected on a second attempt earlier; not signed in to GitHub), desktop-app tools, terminal tools. No project `.mcp.json`. A registry search is available to find more (AVAILABLE_AFTER_CONFIGURATION). None of these is needed by torch-diverge |
| 8 | WebSearch / WebFetch | AVAILABLE (search); AVAILABLE via subagent (fetch) | WebSearch works (US-only index). There is no direct WebFetch tool; the `web-fetch` subagent reads public pages and cannot read private or signed-in ones |
| 9 | Python LSP / code intelligence | NOT_AVAILABLE | No LSP tool was found in the session's tool list or by searching for one. Substitutes: Grep/Glob, `python -m mypy`, `ruff`, `inspect` |
| 10 | GitHub CLI / GitHub MCP | NOT_AVAILABLE (`gh`); AVAILABLE_AFTER_CONFIGURATION (GitHub MCP) | `gh` is not installed and no GitHub connector is configured. The native `git` CLI is used instead. CI logs of a private or signed-in repo cannot be read without the owner signing in |
| 11 | Worktree isolation / agent teams | AVAILABLE (worktrees); NOT_AVAILABLE (teams) | `EnterWorktree` and subagent worktree isolation exist and the repo is a Git repo. Not used yet. No agent-team feature was observed |

Also available: Plan Mode (`EnterPlanMode`/`ExitPlanMode`), background command monitoring, scheduled
tasks and a task list in the app.

## What was NOT done in Phase 0

- No plugin installed, no global or project setting changed, no experimental feature enabled.
- No project skills or hooks created. They are proposed as roadmap item "P0.5 tooling" in
  `docs/IMPROVEMENT_AUDIT.md` and wait for the owner's permission, because hooks change how every
  later edit and command behaves.

## Consequences for the plan

- No LSP: rely on `ruff`, `python -m mypy` and Grep for navigation and type checks.
- No `gh`: CI status is read through the signed-in browser, or the owner pastes logs.
- Research uses WebSearch plus the `web-fetch` subagent for public pages only; anything it cannot
  fetch is labelled "could not verify".
- Subagents are used for independent read-only review. Only one agent edits a given file at a time.
