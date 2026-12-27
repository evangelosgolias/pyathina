"""What macOS adds to the menus of a program by itself.

macOS puts Enter Full Screen into a menu called View, each time it opens. A window
that fills the screen hides the others, and work in athina is with several beside
each other, so the entry is left out. (The green button of a window still does it.)
The way Apple gives for that is a default of the program, which AppKit reads once,
before it first looks at the menu bar. It is registered for this run only: nothing is
written to the user's settings.
"""

from __future__ import annotations

import ctypes
import sys

FULL_SCREEN_ENTRY = b"NSFullScreenMenuItemEverywhere"


def _objc():
    """``send(object or class name, method, *(type, value), result=type)``: a message to an object of
    macOS (AppKit and Foundation are there with Qt)."""
    library = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    for name in ("objc_getClass", "sel_registerName"):
        function = getattr(library, name)
        function.restype, function.argtypes = ctypes.c_void_p, [ctypes.c_char_p]

    def send(target, method: str, *arguments, result=ctypes.c_void_p):
        types, values = [kind for kind, _value in arguments], [value for _kind, value in arguments]
        message = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *types)(("objc_msgSend", library))
        target = library.objc_getClass(target.encode()) if isinstance(target, str) else target
        return message(target, library.sel_registerName(method.encode()), *values)

    return send


def leave_out_full_screen_entry() -> None:
    """Before the program makes its QApplication."""
    if sys.platform != "darwin":
        return
    send = _objc()
    name = send("NSString", "stringWithUTF8String:", (ctypes.c_char_p, FULL_SCREEN_ENTRY))
    no = send("NSNumber", "numberWithBool:", (ctypes.c_bool, False))
    defaults = send("NSDictionary", "dictionaryWithObject:forKey:", (ctypes.c_void_p, no), (ctypes.c_void_p, name))
    send(send("NSUserDefaults", "standardUserDefaults"), "registerDefaults:", (ctypes.c_void_p, defaults), result=None)
