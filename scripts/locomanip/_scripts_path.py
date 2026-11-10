"""Put scripts/ on the import path, so a script in here can import `evaluation`."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
