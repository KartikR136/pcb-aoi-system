"""AOI: Automated Optical Inspection for PCB defects (solder bridges, missing parts)."""

__version__ = "1.0.0"

from .config import DEFAULTS, load_config, save_config, resolve_path  # noqa: F401
from .vision import Inspector, Verdict, Measurements, PASS, REJECT, NO_BOARD  # noqa: F401
