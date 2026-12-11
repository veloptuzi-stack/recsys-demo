"""Common interface implemented by every recommender."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..data import Split, UserIndex


class Recommender:
    """A model that can score *all* items for a set of users.

    ``fit`` receives the full :class:`~recsys.data.Split` (models may use the
    validation part for early stopping, never the test part) and ``score``
    returns a dense ``(len(users), n_items)`` matrix.  Dense scoring keeps the
    evaluation protocol identical for every algorithm: the candidate set and the
    masking are handled once, outside the models.
    """

    name = "base"

    def fit(self, split: Split, seed: int = 0, verbose: bool = False) -> "Recommender":
        raise NotImplementedError

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _user_index(split: Split) -> UserIndex:
        return UserIndex(split.train, split.n_users)

    def config(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_") and k not in (
            "U", "V", "bu", "bi", "mu", "M", "C", "P", "Q")}
