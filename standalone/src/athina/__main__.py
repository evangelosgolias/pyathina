"""athina's standalone app starts here (see launcher.py)."""

import os
import sys
import traceback

from athina.launcher import CHECK_ARGUMENT, UPDATE_ARGUMENT, main, say

if __name__ == "__main__":
    if sys.argv[1:2] not in ([UPDATE_ARGUMENT], [CHECK_ARGUMENT]):
        raise SystemExit(main())
    # Installing an update, or checking it (athina reads what they say):
    # leave with the exit code alone, as the app's crash report is not for
    # these.
    try:
        code = main()
    except BaseException as error:  # noqa: BLE001
        traceback.print_exc()
        say(f"error: {type(error).__name__}: {error}")
        code = 1
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)
