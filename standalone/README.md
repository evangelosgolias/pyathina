# athina's standalone app

athina with its own Python, built with [Briefcase](https://briefcase.readthedocs.io)
for Macs with Apple silicon (a disk image), Windows (an installer) and Linux
(a package for each distribution, on its own Python). It updates itself from
PyPI. How it works, and how to build it: the manual's page *The standalone
app and updates* (`docs/standalone_app.rst`).

- `src/athina/`: the launcher, which is never updated. It starts athina, from
  an update in athina's own folder when there is one, and installs updates
  (`--athina-update <version>`, run by athina's update window).
- `pyproject.toml`: the Briefcase settings (on Linux, the system libraries
  the package depends on).
- `constraints.txt`: the versions of athina's requirements the app comes with.
  `pin_requirements.py` writes it from the Python athina's tests run in.
- `build_app.py`: builds the app and what to hand out, outside the repository.
- `icons/`: the app's icon.

```console
.venv/bin/python standalone/pin_requirements.py
python3.13 standalone/build_app.py         # macOS, on a Mac with Apple silicon
py -3.13 standalone/build_app.py           # Windows
/usr/bin/python3 standalone/build_app.py   # Linux, with the system Python
```

On Linux, Briefcase needs a compiler, Python's headers and the libraries the
package depends on (Debian, Ubuntu):

```console
sudo apt install git python3-dev python3-venv build-essential dpkg-dev \
    $(python3 standalone/build_app.py --linux-requires)
```

GitHub builds them all for each tagged release and puts them on the
release's page (`.github/workflows/standalone.yml`, free for a public
repository); it also runs by hand (Actions > Standalone apps > Run workflow).
GitLab's pipeline (`.gitlab-ci.yml`, the `standalone-*` jobs) builds them
only when a pipeline is run by hand, after the tests pass, and keeps them
as the jobs' artifacts; the macOS job
needs a macOS runner named by the CI/CD variable `MACOS_RUNNER_TAG`.

The launcher's tests are in `tests/test_standalone_launcher.py`.
