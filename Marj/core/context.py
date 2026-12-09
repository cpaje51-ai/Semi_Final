from dataclasses import dataclass

import pandas as pd

from core.data import CleanResult


@dataclass
class AppContext:
    clean: CleanResult
    df: pd.DataFrame        # full cleaned dataset (the models always train on this)
    fdf: pd.DataFrame       # rows inside the sidebar drill-down (used for charts and tables)
    centroids: dict
    focus_muni: str
    focus_brgy: str
