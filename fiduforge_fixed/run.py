"""FiduForge – standalone launcher. Run this directly: python run.py"""
import sys
import os

# Insert the PARENT of fiduforge_fixed into sys.path so that
# 'fiduforge_fixed' is importable as a package, enabling all
# relative imports (both '.' and '..') to resolve correctly.
_here = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_here)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from fiduforge_fixed.gui.launcher import main  # noqa: E402

if __name__ == "__main__":
    main()
