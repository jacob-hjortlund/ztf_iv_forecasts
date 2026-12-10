"""Reading reduced tables, and the failure gate they are checked against, without importing the
simulation side (torch, caustics, lightcurvelynx, sncosmo)."""

import numpy as np
import pandas as pd

# The largest share of the summed weight_sis that failed systems may carry in a run.
FAILURE_GATE = 0.01


def load_reduced(paths, columns=None) -> pd.DataFrame:
    """The concatenation of reduced files, in the order given; only `columns`, in that order, if given."""
    columns = None if columns is None else list(columns)
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def failed_share(failed, weight_sis) -> float:
    """The share of the summed ``weight_sis`` carried by failed systems.

    ``weight_sis`` is the rate weight with the area of the SIS Einstein disc, which a failed system
    keeps, so this is the share of the rate that the failures leave out.
    """
    failed = np.asarray(failed, dtype=bool)
    weight_sis = np.asarray(weight_sis, dtype=float)
    return float(weight_sis[failed].sum() / weight_sis.sum())
