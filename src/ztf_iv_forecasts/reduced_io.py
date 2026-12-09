"""Reading reduced tables, without importing the simulation side (torch, caustics, lightcurvelynx, sncosmo)."""

import pandas as pd


def load_reduced(paths) -> pd.DataFrame:
    """The concatenation of reduced files, in the order given."""
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
