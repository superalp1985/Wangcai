"""Qt compatibility layer for Wangcai.

Prefer PySide6 on this machine because PyQt5 crashes during QApplication startup.
"""

try:
    from PySide6.QtCore import *  # noqa: F403
    from PySide6.QtGui import *  # noqa: F403
    from PySide6.QtWidgets import *  # noqa: F403
    Signal = Signal  # type: ignore[name-defined]  # noqa: F405
except ImportError:
    from PyQt5.QtCore import *  # noqa: F403
    from PyQt5.QtGui import *  # noqa: F403
    from PyQt5.QtWidgets import *  # noqa: F403
    Signal = pyqtSignal  # type: ignore[name-defined]  # noqa: F405
