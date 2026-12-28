# Working on athina

athina (package `pyathina`) is a PyQt6 / pyqtgraph / xarray program for PEEM and X-ray microscopy images, stacks and
spectra. It is a Python successor of an Igor Pro package of the same name. Its results go into scientific publications.
**A wrong number without a word is the worst fault it can have**, worse than a crash.

Write "athina" in lower case in all texts; `pyathina` is the package, the command and the name on PyPI.

## Your part: find and prove, do not change

Unless the owner says otherwise in the chat, you review and hunt for faults, and another agent corrects them. So: no changes to
the program, its tests or its manual, no branches, commits or pushes. Your scripts and reports go into a folder of their own
*beside* the clone (`../athina-reports/`), never into the repository, an issue or a pull request.

One report for each round, `YYYY-MM-DD-topic.md`, with the version and commit you looked at. For each fault:

- **Title**: what goes wrong, for whom, in one sentence.
- **Weight**: wrong result or lost data / crash or hang / misleading / small.
- **Where**: file and function.
- **Proof**: the path of a script that runs by itself with made-up data, and its output.
- **Wrong** and **right**: what comes, what should come, and how you know (theory, Igor's manual, athina's manual, a second way).
- **Cause**, if you found it, and the case beside it that fails as well. An idea for the correction is welcome, in words.

The worst first. A fault without a proof goes into a separate list, "Only suspected". Say what you looked at and what you did not
reach. No remarks on style, no wishes for features. Before you report, look whether the manual states it as a decision, or
`docs/whats_new.rst` says that it is corrected.

What finds the most: whole measurements with a known answer, from the raw file to the number; the same result by two ways; two
datasets that do not quite fit; sequences of real clicks that nobody planned; every sentence of the manual taken at its word.

The rest of this file is for whoever changes the code, and tells you what a good correction must keep to.

## The rule for every correction

> Fix the code that gets something wrong; do not detect the particular case and go around it. A separate case is allowed
> only when the data or the physics really are different, or when the fault is in someone else's software. Then the code
> says why. After changing the code, show that the results that were right before are still the same.

So, for each correction:

1. Reproduce the fault with a small script or test. No proof, no correction.
2. Find the cause, and try the case *beside* the reported one: it usually fails for the same cause.
3. Correct the cause. If one place needs a second special case, write that place anew, more simply.
4. Compare old and new results on many made-up data: integer, float and complex types, NaN, falling and uneven axes, 4D,
   one layer, one row, empty. What was right must stay the same.
5. Add a test that fails before and passes after. Never remove or weaken a test of a right result to make a change pass.

About one correction in five brings a new fault. Read your own diff as a stranger would before you say it is done.

## How athina is meant to be

- **Simple.** One way to do a thing. No second mode, no assistant that guesses, no option for a case that hardly happens.
- **Trust the user.** They are scientists who know their data. Say what is odd in one plain sentence in the status bar and go
  on; refuse only what cannot be right. Do not automate their decisions.
- **Never silent.** If points are left out, a value is guessed or two datasets do not fit, say so.
- **Close to what they know.** Where Igor Pro has an answer (names, consoles, menus), do as Igor does, unless athina's manual
  says otherwise. Do not guess what Igor does: look it up at docs.wavemetrics.com, or ask.
- **Numbers from literature** (binding energies, cross sections, constants) come from primary sources, with the source in the code.
- Drift is measured and applied in pixels. Units and axes play no role in it.
- `log` is the logarithm of base 10 and `ln` the natural one, as in Igor. (The formula boxes of the windows still read `log` as the
  natural one. The owner wants that changed: known, no need to report it.)

## What needs the owner's word first

- New features. The stable version gets corrections only.
- Anything visible: layout, menus, names, keys, colors, defaults. Show a picture first and wait for the answer.
- A choice of definition (what is counted, averaged, normalised). Give the options and your recommendation.
- New packages, and deleting anything you did not make.
- Commits to `main`, pushes, tags, releases and uploads.

Faults you find on the way: report them with the proof. Correct them only if they belong to your task.

## Privacy: this repository is public

Never write names of people, proposal or beamtime numbers, real file or folder names, sample names of unpublished work, private
paths, keys or passwords into code, tests, manual, commit messages, issues or logs. Invent the examples (Fe, Co, `scan_014`).
Never commit measured data.

## Working beside another agent

- Work in your own clone or git worktree, never two agents in one folder. If you are asked to change something: on a branch
  `codex/<topic>` made from the present `main`.
- Never edit, stash, reset or clean the owner's working folder, nor another agent's branch, clone or running programs.
- One topic for each branch, small commits. Fetch and rebase on `main` before you hand over; do not rewrite pushed history.
- If the other agent works on the same files, stop and say so.
- Hand over with: what was wrong, the cause, what changed, the proof (before and after), which tests ran with their result,
  what you did not check, and one plain sentence for What's New.
- Releases are made from `main` by one agent only, after a review by someone who did not write the change.

## Code

- Methods of the main window go into the part of their subject (`pyathina/app_*.py`), not into `app.py`. Calculations go into
  modules without windows (`image_operations.py`, `xmcd.py`, `peak_fit.py` ...), so that windows, consoles and macros share them.
- The menus are one table, `pyathina/app_subject_menus.py`. Entries run a command of the registry (`app_commands.py`).
- A step that changes data keeps units, axes and metadata, goes into the history, can be undone or restored from the backup,
  and can be written by From History as a macro.
- Work of more than about a second runs through the existing progress path with Cancel, never in the main thread. Widgets are
  touched in the main thread only.
- Messages never show a Python error. They say in plain words what happened and what helps.
- Comments and docstrings are short and say *why*. No comments that repeat the code, no dead code, no "just in case".
- Prefer the functions that are there: search before you write a helper.

## Tests

```bash
python tests/run_parallel.py -j 4                      # everything, a process for each module
python tests/run_parallel.py tests.test_xmcd           # one module
python -m unittest discover -s tests                   # everything in one process (finds what one test leaves to the next)
python -m sphinx -W --keep-going -b html docs /tmp/athina-manual
```

- Off screen only: `QT_QPA_PLATFORM=offscreen`. Never start the program with the owner's settings: set `PYATHINA_SETTINGS_FILE` and
  `PYATHINA_AUTOSAVE_DIR` to a temporary place, or call `use_isolated_settings()` before other imports from `pyathina`, as the tests do.
- Never use the real clipboard, a real file dialog, the owner's files, or a delete command that reaches a real shell.
- Tests must pass on macOS, Windows and Linux: an open file can be neither replaced nor deleted on Windows; a folder can have two
  names there (compare with `os.path.samefile`); keys are written ⌘B or Ctrl+B (use `native_shortcut_text`).
- Wait for a condition with a time limit, never for a fixed time. No exact comparison of computed floats.
- Tests share one process: leave no windows, files, settings or macros behind (`tests/qt_cleanup.dispose`).
- Click where the part is drawn (`QTest.mouseClick`); calling the method behind it misses real faults.
- A test that fails now and then has a cause. Find it; do not only run it again.
- Say honestly what ran and what did not. "Should work" is not a result.

## Language

Everything the user reads is plain, short English for people who are not native speakers: no jargon, no marketing. The manual is
part of the change: correct it in `docs/`, together with the entry in `docs/whats_new.rst` under "Next release" (first what can
have given a wrong number, then the rest).
