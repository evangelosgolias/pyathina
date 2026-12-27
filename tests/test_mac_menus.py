"""The entry Enter Full Screen that macOS adds to the View menu is left out: for
this run only, and before the program makes its QApplication."""

from __future__ import annotations

import ctypes
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pyathina.settings import use_isolated_settings

use_isolated_settings()

from pyathina import main
from pyathina.mac_menus import FULL_SCREEN_ENTRY, _objc, leave_out_full_screen_entry


class FullScreenEntryTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "the Mac's own menu bar")
    def test_the_default_is_no_and_only_for_this_run(self) -> None:
        leave_out_full_screen_entry()
        send = _objc()

        def text(value: bytes):
            return send("NSString", "stringWithUTF8String:", (ctypes.c_char_p, value))

        defaults, name = send("NSUserDefaults", "standardUserDefaults"), text(FULL_SCREEN_ENTRY)
        # Registered defaults are kept in memory, in a domain of their own.
        registered = send(defaults, "volatileDomainForName:", (ctypes.c_void_p, text(b"NSRegistrationDomain")))
        value = send(registered, "objectForKey:", (ctypes.c_void_p, name))
        self.assertTrue(value)
        self.assertFalse(send(value, "boolValue", result=ctypes.c_bool))
        self.assertFalse(send(defaults, "boolForKey:", (ctypes.c_void_p, name), result=ctypes.c_bool))

    def test_before_the_program_is_made_and_never_in_its_way(self) -> None:
        calls = []

        def left_out() -> None:
            calls.append("left out")
            raise OSError("no such library")

        def made(_arguments) -> None:
            calls.append("made")
            raise SystemExit

        parts = ("_install_macos_tsm_stderr_filter", "migrate_legacy_names", "configure_logging", "install_exception_hooks", "configure_plot_theme")
        with patch.multiple(main, **{part: lambda: None for part in parts}, _started_again_alone=lambda: False,
                            leave_out_full_screen_entry=left_out, QApplication=made), self.assertRaises(SystemExit):
            main.main()
        self.assertEqual(calls, ["left out", "made"])


if __name__ == "__main__":
    unittest.main()
