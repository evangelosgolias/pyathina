# athina's standalone app

athina with its own Python, built with [Briefcase](https://briefcase.readthedocs.io).
It updates itself from PyPI. How it works, and how to build it: the manual's
page *The standalone app and updates* (`docs/standalone_app.rst`).

- `src/athina/`: the launcher, which is never updated. It starts athina, from
  an update in athina's own folder when there is one, and installs updates
  (`--athina-update <version>`, run by athina's update window).
- `pyproject.toml`: the Briefcase settings.
- `constraints.txt`: the versions of athina's requirements the app comes with.
  `pin_requirements.py` writes it from the Python athina's tests run in.
- `build_app.py`: builds the app and its disk image, outside the repository.
- `icons/`: the app's icon.

```console
.venv/bin/python standalone/pin_requirements.py
python3.13 standalone/build_app.py
```

The launcher's tests are in `tests/test_standalone_launcher.py`.
