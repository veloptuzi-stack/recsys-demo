"""Model registry used by the experiment runner and the web service."""

from .bpr import BPR, BPRConfig
from .ccr import CCR, CCRConfig
from .pmf import PMF, PMFConfig
from .popularity import Popularity, PopularityConfig

__all__ = [
    "BPR", "BPRConfig", "CCR", "CCRConfig", "PMF", "PMFConfig",
    "Popularity", "PopularityConfig",
]

MODELS = {
    "pop": Popularity,
    "pmf": PMF,
    "bpr": BPR,
    "ccr": CCR,
}
