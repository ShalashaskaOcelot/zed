# Phase 73 — Kernels get the project environment, and a `.env` file

Kind: **mixed**. Part 1 is a change to existing behaviour (kernels already have
an environment; it is just the wrong one), so if a kernel still cannot see a
shell variable afterwards the item stays open. Part 2 is a new feature — Zed
reads dotenv files nowhere today — so once it demonstrably works, refinements
become new items.

Promoted from `backlog.md` at the user's request 2026-12-02, as a 6th phase.
Reported with a reproduction: a notebook that runs in VS Code fails in Zed with
`ConfigurationError: client_id must be provided or set the APS_CLIENT_ID
environment variable`, and the only workaround is `$env:` in a terminal followed
by launching Zed from that same terminal.

## What is actually wrong (verified 2026-12-02)

`LocalKernelSpecification::command` (`kernels/native_kernel.rs`) applies ONLY
`kernelspec.env` — the `env` block inside `kernel.json`. Everything else the
kernel sees is inherited from Zed's own process environment. That is the whole
story, and it explains the workaround exactly.

Zed already solves this for everything else. `project/src/environment.rs`
computes a per-directory environment — the login-shell environment plus direnv,
under the `load_direnv` setting — and terminals, the debugger, the LSP store,
the git store and the agent servers all consume it. **The `repl` crate
references `ProjectEnvironment` nowhere.** So a kernel today misses the shell
environment and `.envrc`, not just `.env`.

VS Code's behaviour, for reference: its Python extension has a `python.envFile`
setting defaulting to `${workspaceFolder}/.env`, reads it, and injects the
result into the processes it launches.

## Part 1 — launch kernels with the project environment

The real fix, and it brings direnv along for free.

- [x] Resolve the environment before building the kernel command, the way
      `terminals.rs` does (`resolve_directory_environment` →
      `ProjectEnvironment::directory_environment(abs_path, cx)`, which returns a
      `Shared<Task<Option<HashMap<String, String>>>>`). Both kernel launch sites
      can reach a `Project`: `notebook_ui.rs` holds one directly, and `Session`
      can go through its editor.
- [x] Thread the resolved map into `NativeRunningKernel::new`, which currently
      takes no environment at all. Prefer passing the resolved map over passing
      a `ProjectEnvironment` handle, so the kernel code stays decoupled and
      testable.
- [x] Apply it when building the command, UNDER `kernelspec.env`: the
      kernelspec is the more specific source and must win on a clash.
- [x] Decided: LOCAL kernels only. WSL and SSH kernels run on the far side of
      a boundary where a local shell environment is meaningless, and injecting
      one could point them at paths that do not exist there. Stated in the
      helper's doc comment so it is not re-litigated. A local shell environment is
      meaningless on the far side of a WSL or SSH boundary, so the likely answer
      is "local kernels only" — say so explicitly rather than leaving it
      implied.
- [x] Unit-test the layering: project env applies, kernelspec env overrides it
      on a clash, and no environment resolving still launches.

## Part 2 — read a `.env` file

- [ ] Add a setting for the path, defaulting to the worktree's `.env`. Match
      VS Code's shape (a single file path) rather than inventing a list.
- [ ] Layer it between the two: project environment → `.env` → `kernelspec.env`.
      A `.env` is more specific than the ambient shell, less specific than a
      kernelspec written for that kernel.
- [ ] Parse it properly: `KEY=value`, `#` comments, blank lines, `export `
      prefixes, and quoted values. Do not hand-roll more than that — if a well
      maintained dotenv crate is already in the tree or is trivially addable,
      prefer it to another parser.
- [ ] **Never log the values.** A `.env` holds secrets; the existing
      `applying env to command` line logs KEYS only and must stay that way.
      Check nothing else in the launch path logs the map.
- [ ] A missing `.env` is normal, not an error. A malformed one should warn
      once with the path and keep going.
- [ ] Unit-test the parser against the awkward cases above, and test that a
      `.env` value loses to `kernelspec.env` and beats the project environment.
- [ ] Document both parts in `docs/src/repl.md`.
- [ ] `./script/clippy` clean and `cargo test -p repl` passes.

## User tests (runtime)

- [ ] Launch Zed from a shortcut (NOT from a prepared terminal), open the
      reported notebook, and run the auth cell: it should now find the
      variables.
- [ ] A variable set only in `.envrc` (direnv) reaches a kernel.
- [ ] A variable set only in `.env` reaches a kernel.
- [ ] A kernelspec with its own `env` block still wins over both.
- [ ] Nothing secret appears in `zed: open log` after a kernel launch.
