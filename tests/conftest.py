"""Pytest configuration for stable local imports.

This allows tests to run both from the project directory:

    pytest

and from the parent `code/` directory:

    pytest parking-availability-prediction-system
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
