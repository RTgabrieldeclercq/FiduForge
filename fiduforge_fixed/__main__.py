"""FiduForge – package entry point. Run as: python -m fiduforge_fixed (from parent dir)"""
import sys
import os

_here = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_here)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from fiduforge_fixed.gui.launcher import main  # noqa: E402

if __name__ == "__main__":
    main()
