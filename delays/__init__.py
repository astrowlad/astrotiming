"""delays v3 — time lags between energy bands for transient and persistent sources."""

from .core import LagConfig, analyze_pair, combine_lags, summarize_lags  # noqa: F401
from .io import Band, EventList, load_events, parse_band  # noqa: F401
from .lightcurve import adaptive_lightcurve  # noqa: F401
from .pipeline import run  # noqa: F401

__version__ = "3.0.0"
