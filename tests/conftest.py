"""Pytest configuration adding targetdiff/ to sys.path."""
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
_TARGETDIFF_ROOT = os.path.join(_REPO_ROOT, 'targetdiff')
if _TARGETDIFF_ROOT not in sys.path:
    sys.path.insert(0, _TARGETDIFF_ROOT)
