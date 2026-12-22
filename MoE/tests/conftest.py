from __future__ import annotations

from pathlib import Path
import sys

MOE_ROOT = Path(__file__).resolve().parents[1]
if str(MOE_ROOT) not in sys.path:
    sys.path.insert(0, str(MOE_ROOT))
