"""Default hyper-parameters for the four systems compared in part 1.

The values were selected on the *validation* split only (see ``docs/part1_report.md``
for the search ranges).  The test split is never used for tuning.
"""

from __future__ import annotations

from .models import BPRConfig, CCRConfig, PMFConfig, PopularityConfig

#: popularity baseline: "most rated item" (the literal assignment definition)
POP = PopularityConfig(mode="count")

#: PMF: rating-oriented MF, ALS solver (chapter 2).  12 ALS sweeps is where the
#: validation RMSE plateaus on MovieLens-100K.
PMF = PMFConfig(solver="als", dim=5, als_reg=5.0, als_iters=20, init_std=0.01)

#: BPR: implicit-feedback pairwise ranking.  Explicit ratings are binarised at
#: 4 stars (standard conversion for top-N evaluation), items rated below 4 are
#: simply not used as positives.
BPR = BPRConfig(dim=30, lr=0.05, reg=0.01, epochs=30, neg_per_pos=1,
                init_std=0.05, positive_threshold=4.0)

#: CCR: logistic ranking with the user's rating-conditioned preference context.
CCR = CCRConfig(dim=20, lr=0.005, reg=0.02, epochs=50, rho=3, init_std=0.05)

#: epoch budgets + early-stopping patience for the iterative models
MAX_EPOCHS = {"bpr": 30, "ccr": 55}
PATIENCE = {"bpr": 5, "ccr": 10}
