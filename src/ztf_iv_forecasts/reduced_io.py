"""Reading reduced tables, the run settings they record, and the failure gate they are checked against,
without importing the simulation side (torch, caustics, lightcurvelynx, sncosmo)."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ztf_iv_forecasts.conditions import LEGACY_LF_MODEL, LEGACY_SAMPLING

# The largest share of the summed weight_sis that failed systems may carry in a run.
FAILURE_GATE = 0.01

# The run settings that a reduced table records in its schema metadata, each with the value that a
# table without the key is taken to have: such a table was written before the setting existed, when
# that value was the only one a run could have. ``lf_model`` is the luminosity-function model of the
# core-collapse classes (conditions.LF_MODELS), which for such a table is conditions.LEGACY_LF_MODEL
# ("vincenzi21"), not the default of a new run, ``sampling`` how the source positions were drawn
# (conditions.SAMPLING_MODES), which for such a table is conditions.LEGACY_SAMPLING ("caustic"), again
# not the default of a new run, and ``sfd_recalibration`` the factor by which the simulation multiplied
# the SFD map's E(B-V) (sky.SFD_RECALIBRATION, 0.86 since the Schlafly & Finkbeiner 2011 recalibration;
# 1.0, the raw map value, before it). The report and the pilot summary refuse a class whose tables mix
# two values of any of them.
RUN_SETTING_DEFAULTS = {"lf_model": LEGACY_LF_MODEL, "sampling": LEGACY_SAMPLING, "sfd_recalibration": 1.0}


def load_reduced(paths, columns=None) -> pd.DataFrame:
    """The concatenation of reduced files, in the order given; only `columns`, in that order, if given."""
    columns = None if columns is None else list(columns)
    return pd.concat([pd.read_parquet(path, columns=columns) for path in paths], ignore_index=True)


def schema_record(path) -> dict:
    """The JSON values of a parquet file's schema metadata, keyed by name; only the footer is read.

    Keys whose value is not JSON (pandas writes its own ``pandas`` key, which is) are left out.
    """
    record = {}
    for key, value in (pq.read_schema(path).metadata or {}).items():
        try:
            record[key.decode()] = json.loads(value)
        except ValueError:
            continue
    return record


def run_settings(record) -> dict:
    """The run settings of ``RUN_SETTING_DEFAULTS`` in a table's schema record (``schema_record``), each
    with its default where the record lacks it."""
    return {key: record.get(key, default) for key, default in RUN_SETTING_DEFAULTS.items()}


def failed_share(failed, weight_sis) -> float:
    """The share of the summed ``weight_sis`` carried by failed systems.

    ``weight_sis`` is the rate weight with the area of the SIS Einstein disc, which a failed system
    keeps, so this is the share of the rate that the failures leave out.
    """
    failed = np.asarray(failed, dtype=bool)
    weight_sis = np.asarray(weight_sis, dtype=float)
    return float(weight_sis[failed].sum() / weight_sis.sum())
