"""Compatibility import for saved experiment scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'sass-viewer'))
from correlation import *  # noqa: F403
