from __future__ import annotations

import pandas as pd
from lifelines.datasets import load_gbsg2

COVARIATES = ["horTh_yes", "age", "tsize", "pnodes", "progrec", "estrec"]

READABLE_NAMES = {
    "horTh_yes": "hormone therapy",
    "age": "age (years)",
    "tsize": "tumour size (mm)",
    "pnodes": "positive lymph nodes",
    "progrec": "progesterone receptor (fmol)",
    "estrec": "oestrogen receptor (fmol)",
}


def load_study_data() -> pd.DataFrame:
    """German Breast Cancer Study Group trial 2.

    686 node-positive breast cancer patients followed for recurrence-free
    survival, from Schumacher et al., J. Clin. Oncol. 12(10), 2086-2093, 1994.
    """
    data = load_gbsg2().copy()
    data["horTh_yes"] = (data["horTh"] == "yes").astype(float)
    data["postmenopausal"] = (data["menostat"] == "Post").astype(float)
    return data
