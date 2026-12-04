---
title: REPL - Jupyter Kernels in Zed
description: Run code interactively in Zed with built-in Jupyter kernel support. Execute Python, TypeScript, R, and more inline.
---

# REPL

## Getting started

Zed's built-in REPL uses [Jupyter kernels](https://docs.jupyter.org/en/latest/projects/kernels.html) so you can run code interactively in regular editor files.

<figure style="width: 100%; margin: 0; overflow: hidden; border-top-left-radius: 2px; border-top-right-radius: 2px;">
    <video loop controls playsinline>
        <source
            src="https://customer-snccc0j9v3kfzkif.cloudflarestream.com/aec66e79f23d6d1a0bee5e388a3f17cc/downloads/default.mp4"
            type='video/mp4; codecs="avc1.4D401E, mp4a.40.2"'
        />
    </video>
</figure>

## Installation

Zed supports running code in multiple languages. To get started, you need to install a kernel for the language you want to use.

**Currently supported languages:**

- [Python (ipykernel)](#python)
- [TypeScript (Deno)](#typescript-deno)
- [R (Ark)](#r-ark)
- [R (Xeus)](#r-xeus)
- [Julia](#julia)
- [Scala (Almond)](#scala)

Once installed, you can start using the REPL in the respective language files, or other places those languages are supported, such as Markdown. If you recently added the kernels, run the {#action repl::RefreshKernelspecs} command to make them available in the editor.

![Markdown documents become notebooks](https://images.zed.dev/blog/repl/typescript-deno-kernel-markdown.png)

## Using the REPL

To start the REPL, open a file with the language you want to use and use the {#action repl::Run} command (defaults to `ctrl-shift-enter` on macOS) to run a block, selection, or line. You can also click on the REPL icon in the toolbar.

The {#action repl::Run} command will be executed on your selection(s), and the result will be displayed below the selection.

Outputs can be cleared with the {#action repl::ClearOutputs} command, or from the REPL menu in the toolbar.

### Cell mode

Zed supports [notebooks as scripts](https://jupytext.readthedocs.io/en/latest/formats-scripts.html) using the `# %%` cell separator in Python and `// %%` in TypeScript. This allows you to write code in a single file and run it as if it were a notebook, cell by cell.

The {#action repl::Run} command will run each block of code between the `# %%` markers as a separate cell.

```python
# %% Cell 1
import time
import numpy as np

# %% Cell 2
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
from matplotlib import style
style.use('ggplot')
```

## Language specific instructions

### Python {#python}

#### Global environment

To set up your current Python to have an available kernel, run:

```sh
pip install ipykernel
python -m ipykernel install --user
```

#### Conda Environment

```sh
source activate myenv
conda install ipykernel
python -m ipykernel install --user --name myenv --display-name "Python (myenv)"
```

#### Virtualenv with pip

```sh
source activate myenv
pip install ipykernel
python -m ipykernel install --user --name myenv --display-name "Python (myenv)"
```

> Note: **On macOS, your system Python will _not_ work**. Either set up [pyenv](https://github.com/pyenv/pyenv?tab=readme-ov-file#installation) or use a virtual environment. Zed uses separate selections for the Python [toolchain](./configuring-languages.md#toolchains) and REPL kernel. If diagnostics differ from the REPL, align the toolchain with the kernel using {#action toolchain::Select}. Read more about the [toolchain selector for Python](./languages/python.md#selecting-a-toolchain).

### R (Ark Kernel) {#r-ark}

Install [Ark](https://github.com/posit-dev/ark/releases) by downloading the release for your operating system. For example, for macOS just unpack `ark` binary and put it into `/usr/local/bin`. Then run:

```sh
ark --install
```

### R (Xeus Kernel) {#r-xeus}

- Install [Xeus-R](https://github.com/jupyter-xeus/xeus-r)
- Install the R Extension for Zed (search for `R` in Zed Extensions)

<!--
TBD: Improve R REPL (Ark Kernel) instructions
-->

### TypeScript: Deno {#typescript-deno}

- [Install Deno](https://docs.deno.com/runtime/manual/getting_started/installation/) and then install the Deno jupyter kernel:

```sh
deno jupyter --install
```

<!--
TBD: Improve R REPL (Ark Kernel) instructions
-->

### Julia

- Download and install Julia from the [official website](https://julialang.org/downloads/).
- Install the Julia Extension for Zed (search for `Julia` in Zed Extensions)

<!--
TBD: Improve Julia REPL instructions
-->

### Scala

- [Install Scala](https://www.scala-lang.org/download/) with `cs setup` (Coursier):
  - `brew install coursier/formulas/coursier && cs setup`
- REPL (Almond) [setup instructions](https://almond.sh/docs/quick-start-install):
  - `brew install --cask temurin` (Eclipse foundation official OpenJDK binaries)
  - `brew install coursier/formulas/coursier && cs setup`
  - `coursier launch --use-bootstrap almond -- --install`

## Changing which kernel is used per language {#changing-kernels}

Zed automatically detects available kernels and organizes them in the kernel picker:

- **Recommended**: The Python environment matching your active toolchain (if detected)
- **Python Environments**: Virtual environments (venv, virtualenv, Poetry, Pipenv, Conda, uv, etc.)
- **Jupyter Kernels**: Installed Jupyter kernelspecs
- **Remote Servers**: Connected remote Jupyter servers

### Installing ipykernel

Python environments appear in the picker even if ipykernel is not installed. Environments missing ipykernel are dimmed and labeled "ipykernel not installed." When you select one, Zed automatically runs `pip install ipykernel` in that environment and activates it once installation completes.

### How Zed Recommends Kernels

When you run code, Zed selects a kernel automatically:

1. **Active toolchain match**: If a Python environment matches your active toolchain and has ipykernel, Zed uses it
2. **First available Python env**: Otherwise, the first Python environment with ipykernel
3. **Language-based fallback**: If no Python envs are ready, Zed picks a Jupyter kernel matching the code block's language

You can override this by explicitly selecting a kernel from the picker.

### Setting Default Kernels

To configure a different default kernel for a language, you can assign a kernel for any supported language in your `settings.json`:

```json [settings]
{
  "jupyter": {
    "kernel_selections": {
      "python": "conda-env",
      "typescript": "deno",
      "javascript": "deno",
      "r": "ark"
    }
  }
}
```

### Notebook Run Landing Mode

In a notebook, running a cell with `ctrl-enter` (run) or `shift-enter` (run and advance) lands in command mode by default, so single-key cell shortcuts stay active. You can change this with the `repl.notebook_run_landing_mode` setting in your `settings.json`:

```json [settings]
{
  "repl": {
    "notebook_run_landing_mode": "command"
  }
}
```

- `command` (default): always land in command mode.
- `edit`: always land in edit mode, with the cursor in the cell's editor.
- `remember`: land in whatever mode you were in when you triggered the run — running from the editor keeps you editing (the next cell, for `shift-enter`); running from command mode stays in command mode.

### Notebook Follow Mode

"Follow Running Cell" (the toggle in the notebook's control sidebar) keeps the notebook with the cell that is executing as a batch run — Run All, Run Above, Run Below — walks down the cells. `repl.notebook_follow_mode` chooses how it does that:

```json [settings]
{
  "repl": {
    "notebook_follow_mode": "minimal"
  }
}
```

- `minimal` (default): pin each cell near the top of the viewport as it starts running. The viewport moves for every cell; the selection is never touched.
- `page`: move a page at a time. The viewport holds still while the running cell is on screen, and when execution passes the fold the newly-reached cell becomes the top of the viewport — so a long run turns the notebook page by page instead of nudging continuously. The selection moves with execution instead, which is what shows progress, and the last page stops with the final cell in view rather than scrolling into blank space.

Because `page` moves the selection, entering edit mode turns follow mode off (in both modes): following is for watching a run, and it must not drag the selection out from under you while you are typing. Switch it back on with the toggle when you want to go back to watching.

### Notebook Runtime Timers

A notebook's kernel status strip can show two optional timers, both off by default:

```json [settings]
{
  "repl": {
    "notebook_show_execution_time": true,
    "notebook_show_kernel_uptime": true
  }
}
```

- `notebook_show_execution_time`: a running total (`Exec`) of the time this notebook's cells have spent executing. It only counts while a cell is running, so it pauses between cells, and it resets whenever the kernel starts, restarts, or is switched.
- `notebook_show_kernel_uptime`: how long the kernel has been running (`Up`). It keeps counting while the kernel is idle, freezes at its final value when the kernel stops, and resets on restart.

A third setting changes what the execution timer measures:

```json [settings]
{
  "repl": {
    "notebook_reset_execution_time_on_run_all": true
  }
}
```

With `notebook_reset_execution_time_on_run_all` on (default `false`), Run All zeroes the tally before it starts, so the number is the cost of that one end-to-end pass rather than of everything run since the kernel started. Run Above, Run Below and running a multi-cell selection never reset it — none of them mean "the whole notebook". It only has a visible effect when `notebook_show_execution_time` is on.

### Line Numbers

Notebook cells hide line numbers by default. To show them in every notebook:

```json [settings]
{
  "repl": {
    "notebook_show_line_numbers": true
  }
}
```

The setting is only the starting point. In a notebook's command mode (press
`escape` to leave a cell's editor) two keys override it, following Jupyter's own
convention:

| Key | Effect |
| --- | --- |
| `l` | Toggles line numbers on the focused cell alone |
| `shift-l` | Toggles line numbers for the whole notebook, clearing any per-cell overrides |

Neither key writes back to `settings.json`: the overrides last for as long as
the notebook is open, and every notebook still opens on whatever
`notebook_show_line_numbers` says. A cell's own override wins over the
notebook's, which wins over the setting.

Turning numbers on widens the cell by the number column, so the code shifts
right — the same as in Jupyter and VS Code. Only the numbers appear: the cell
gutter never shows breakpoints, code-action icons, runnable arrows or
git-diff markers.

### Kernel Environment

Kernels launched by Zed inherit the same environment a terminal opened in that directory would get: your login shell's environment plus anything [direnv](https://direnv.net) exports from an `.envrc`, governed by the existing `load_direnv` setting. This means variables set in your shell profile reach a kernel whether you start Zed from a terminal or from a desktop shortcut.

On top of that, Zed reads a `.env` file, the same idea as VS Code's `python.envFile`:

```json [settings]
{
  "repl": {
    "env_file": ".env"
  }
}
```

The path is relative to the worktree root unless absolute, and a missing file is not an error. Set it to an empty string to read no file at all.

Where the same variable is set in more than one place, the more specific source wins:

1. the shell / direnv environment (most general),
2. the `.env` file,
3. the `env` block in the kernel's own `kernel.json` (most specific).

This applies to locally launched kernels. WSL and remote (SSH, Jupyter server) kernels run on the far side of a boundary where a local environment does not apply, so they are unaffected.

<div class="warning">

A `.env` usually holds secrets. Zed never writes these values to its log — only the number of variables applied — but the file itself is ordinary text, so keep it out of version control.

</div>

## Interactive Input

When code execution requires user input (such as Python's `input()` function), the REPL displays an input prompt below the cell output.

Type your response in the text field and press `Enter` to submit. The kernel receives your input and continues execution.

For password inputs, characters appear masked with asterisks for security.

If execution is interrupted while an input prompt is active, the prompt automatically clears when the kernel returns to idle state.

## Debugging Kernelspecs

Available kernels are shown via the {#action repl::Sessions} command. To refresh the kernels you can run, use the {#action repl::RefreshKernelspecs} command.

If you have `jupyter` installed, you can run `jupyter kernelspec list` to see the available kernels.

```sh
$ jupyter kernelspec list
Available kernels:
  ark                   /Users/z/Library/Jupyter/kernels/ark
  conda-base            /Users/z/Library/Jupyter/kernels/conda-base
  deno                  /Users/z/Library/Jupyter/kernels/deno
  python-chatlab-dev    /Users/z/Library/Jupyter/kernels/python-chatlab-dev
  python3               /Users/z/Library/Jupyter/kernels/python3
  ruby                  /Users/z/Library/Jupyter/kernels/ruby
  rust                  /Users/z/Library/Jupyter/kernels/rust
```

> Note: Zed makes best effort usage of `sys.prefix` and `CONDA_PREFIX` to find kernels in Python environments. If you want to explicitly control this, run `python -m ipykernel install --user --name myenv --display-name "Python (myenv)"` to install the kernel directly while in the environment.
