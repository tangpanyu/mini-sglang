#!/usr/bin/env python3
"""Compatibility entry; the reusable tool lives in tools/sass-viewer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'sass-viewer'))
from navigator import PAGE, SCRIPT, extract, main

if __name__ == '__main__':
    main()
