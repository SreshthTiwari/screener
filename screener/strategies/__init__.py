from . import levels  # noqa: F401  (registers level features)
from .engine import Strategy
from .specs import SPECS


def make(strategy_id: str, params: dict | None = None) -> Strategy:
    return Strategy(SPECS[strategy_id], params)
