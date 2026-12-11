"""The report table: every strategy of the chosen slices, evaluated for every supernova class and for
the classes summed.

``load_samples`` reads a directory of reduced tables (``<class>_seed<n>_reduced.parquet``, see
``reduce.py``) into one ``ReducedSample`` per class, with all the rows of all its seeds.
``build_table`` evaluates each distinct strategy once per class with ``evaluate_strategy``, every
strategy of a class with the same random stream, and gives one row per slice, strategy and class: the
slice's name, every field of ``StrategyResult`` except its four arrays of Δt_disc entries, and the
ratios of the identification, before-peak, spectroscopic and spectroscopic before-peak rates to those
of the reference strategy (``strategies.REFERENCE``) with their paired errors. Each strategy also gets
a row with ``sn_class == "all"``: its rates and yields are the sums over the classes and their errors
the roots of the summed squares, its effective sample sizes are those of the sum, and its Δt_disc
quantiles (of every identified system, and of the spectroscopic sample) and their bootstrap errors come
from the Δt_disc values of all the classes together, resampled by system.

The columns (``COLUMNS``), in order: ``slice``; the class, the strategy (``label``, ``cadence``,
``exposures``, ``staggered``, ``area_deg2``, ``budget_used``, ``uses_budget``) and ``n_total``; the
identification, spectroscopic and before-peak rates (``rate``, ``rate_spec``, ``rate_before_peak``)
with their errors (``_se``) and effective sample sizes (``ess``, ``ess_spec``, ``ess_before_peak``);
``n_identified`` and ``top_share``; the three yields per year with their errors; the Δt_disc quantiles
``dt_q16``, ``dt_q50``, ``dt_q84`` with their errors; ``rate_rel`` and ``rate_before_peak_rel`` with
their errors. Then the columns added with the spectroscopic before-peak rate, in which each system
identified before peak is weighted by its efficiency of spectroscopic follow-up:
``rate_spec_before_peak``, its error and ``ess_spec_before_peak``; ``yield_spec_before_peak_per_year``
and its error; ``dt_spec_q16``, ``dt_spec_q50``, ``dt_spec_q84``, the Δt_disc quantiles of the
spectroscopic sample (every identified system weighted by its efficiency), with their errors; and
``rate_spec_rel`` and ``rate_spec_before_peak_rel`` with their errors. A table written before these
were added has the other columns, with the same names, in the same places, and for the same samples,
seed, realisations and chunk size the same values: their bootstraps draw after the others.

Run as ``python -m ztf_iv_forecasts.report``; it writes ``strategy_table.parquet``,
``strategy_table.csv`` and ``report_meta.json``. The command checks its arguments and the reduced
files' footers before it loads anything, then writes ``report_meta.json`` before evaluating and again,
with ``table_rows``, at the end. The record holds the arguments, the files read per class (name, seed,
rows), the classes of ``conditions.SN_CLASSES`` without a file (``missing_classes``, also logged), the
distinct ``reduce_commit`` and ``faint_margin`` of each class's files, the distinct run settings of
each class's files (``run_settings``: the luminosity-function model ``lf_model``, the sampling of
source positions ``sampling`` and the reddening factor ``sfd_recalibration``, where a file that records
none counts as ``"vincenzi21"``, ``"caustic"`` and 1.0; a class whose files mix two values is refused
before anything is evaluated), for each
magnification-bounded class the distinct settings of its bound (``mu_bounds``) and the checks of the
cuts, the depths and the brightening shifts against it (``mu_bound_checks``, see ``_bound_errors``: a
cut fainter than the bound's, cuts that ask for no detection brighter than the cut, a current deepest
depth deeper than the bound's, or a shift that leaves less than ``MIN_FAINT_MARGIN_MAG`` of its
smallest margin, is refused; files of different margins may be pooled),
this repository's commit and
whether its tracked files are modified, the cuts (``--min-brighter-than-cut`` sets their
``min_brighter_than_cut``; a record without that key was written when one bright detection was the
rule), the chunk size and numpy's version. Besides numpy,
pandas and pyarrow, only the light modules are imported; they need astropy (``cosmology.py``, for the
distance modulus) but not torch, caustics, lightcurvelynx or sncosmo, so the report runs without the
simulation stack.
"""

import argparse
import json
import logging
import math
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ztf_iv_forecasts.conditions import DEEPEST_DEPTH, FILTERS, MIN_MARGIN_MAG, SN_CLASSES
from ztf_iv_forecasts.identify import Cuts
from ztf_iv_forecasts.magnification_bound import bound_settings
from ztf_iv_forecasts.rates import (
    CHUNK_SIZE,
    DT_QUANTILES,
    SAMPLE_COLUMNS,
    ReducedSample,
    StrategyResult,
    evaluate_strategy,
    paired_ratio,
    weighted_quantile,
    weighted_quantile_errors,
)
from ztf_iv_forecasts.reduced_io import RUN_SETTING_DEFAULTS, load_reduced, run_settings, schema_record
from ztf_iv_forecasts.strategies import REFERENCE, named_slices, strategy_grid

logger = logging.getLogger(__name__)

_PACKAGE_DIR = Path(__file__).resolve().parent
_REDUCED_NAME = re.compile(r"(?P<sn_class>.+)_seed(?P<seed>\d+)_reduced\.parquet")
_REDUCTION_KEYS = ("reduce_commit", "faint_margin")
# The settings of the bound that a magnification-bounded table records: mu_cap, mu_margin_mag, mu_floor,
# m_cut and deepest_depth (see magnification_bound.bound_settings).
_BOUND_KEYS = tuple(bound_settings())
# The least faint margin a brightening --class-mag-shift may leave of the reduction's, and of the margin
# of a magnification bound: conditions.MIN_MARGIN_MAG, also the smallest margin a bound may have, so a
# run at that margin passes the report without a shift.
MIN_FAINT_MARGIN_MAG = MIN_MARGIN_MAG
# How much deeper (mag) the current deepest depth (conditions.DEEPEST_DEPTH) may be than the depth a
# magnification-bounded table records before the class is refused: rounding only.
DEPTH_TOLERANCE_MAG = 1e-9
_LEAD_TIME_ARRAYS = ("dt_values", "dt_weights", "dt_groups", "dt_eps")
# The rates compared with the reference strategy's, and the columns of their ratios: the two the table had
# before the spectroscopic before-peak rate was added, and the two added with it.
_RATIOS = {"rate": "rate_rel", "rate_before_peak": "rate_before_peak_rel"}
_ADDED_RATIOS = {"rate_spec": "rate_spec_rel", "rate_spec_before_peak": "rate_spec_before_peak_rel"}
_RESULT_COLUMNS = [f.name for f in fields(StrategyResult) if f.name not in _LEAD_TIME_ARRAYS]
# The fields of a result added with the spectroscopic before-peak rate, the last of StrategyResult's scalar
# fields. Their columns, and those of the ratios added with them, follow every column the table had before,
# so that those keep their places.
_ADDED_COLUMNS = _RESULT_COLUMNS[_RESULT_COLUMNS.index("rate_spec_before_peak"):]
COLUMNS = (["slice"] + _RESULT_COLUMNS[:-len(_ADDED_COLUMNS)]
           + [column for rel in _RATIOS.values() for column in (rel, f"{rel}_se")]
           + _ADDED_COLUMNS + [column for rel in _ADDED_RATIOS.values() for column in (rel, f"{rel}_se")])
_RATES = ("rate", "rate_spec", "rate_before_peak", "rate_spec_before_peak")
_ESS = {"rate": "ess", "rate_spec": "ess_spec", "rate_before_peak": "ess_before_peak",
        "rate_spec_before_peak": "ess_spec_before_peak"}
_YIELDS = ("yield_per_year", "yield_spec_per_year", "yield_before_peak_per_year", "yield_spec_before_peak_per_year")
# The fields of a result that depend on the strategy only, which the row of the classes summed shares.
_STRATEGY_FIELDS = ("label", "cadence", "exposures", "staggered", "area_deg2", "budget_used", "uses_budget")
_DT_COLUMNS = tuple(f"dt_q{round(100 * q)}" for q in DT_QUANTILES)  # dt_q16, dt_q50, dt_q84
_DT_SPEC_COLUMNS = tuple(f"dt_spec_q{round(100 * q)}" for q in DT_QUANTILES)  # dt_spec_q16, dt_spec_q50, dt_spec_q84


def _reduced_files(reduced_dir) -> dict[str, list[Path]]:
    """The reduced files in `reduced_dir` by class, in order of class name, each class's in order of seed.

    Raises FileNotFoundError if there is none, and ValueError for a file not named
    ``<class>_seed<n>_reduced.parquet``.
    """
    by_class = {}
    for path in Path(reduced_dir).glob("*_reduced.parquet"):
        match = _REDUCED_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"{path} is not named <class>_seed<n>_reduced.parquet")
        by_class.setdefault(match["sn_class"], []).append((int(match["seed"]), path))
    if not by_class:
        raise FileNotFoundError(f"no *_reduced.parquet file in {reduced_dir}")
    return {sn_class: [path for _, path in sorted(files)] for sn_class, files in sorted(by_class.items())}


def _file_records(files) -> dict[str, list[dict]]:
    """For each class of `files` (as ``_reduced_files`` gives them), each file's name, seed and number
    of rows, the ``reduce_commit`` and ``faint_margin`` of the reduction record in its schema metadata
    (None where it has none), the run settings it records (``reduced_io.run_settings``, with their
    defaults where it records none) and, as ``mu_bound``, the settings of its magnification bound for a
    magnification-bounded file (None for a key it lacks), or None. Only the parquet footers are read.

    Raises ValueError for a file whose number of rows differs from the number of simulated systems it
    records (``num_samples``): it does not hold every system of its run. A file without that record is
    accepted.
    """
    records = {}
    for sn_class, paths in files.items():
        records[sn_class] = []
        for path in paths:
            num_rows = pq.read_metadata(path).num_rows
            recorded = schema_record(path)
            num_samples = recorded.get("num_samples")
            if num_samples is not None and num_samples != num_rows:
                raise ValueError(
                    f"{path} has {num_rows} rows but records num_samples = {num_samples}: "
                    "it does not hold every simulated system of its run"
                )
            settings = run_settings(recorded)
            records[sn_class].append({
                "name": path.name, "seed": int(_REDUCED_NAME.fullmatch(path.name)["seed"]), "rows": num_rows,
                "reduce_commit": recorded.get("reduce_commit"), "faint_margin": recorded.get("faint_margin"),
                **settings,
                "mu_bound": ({key: recorded.get(key) for key in _BOUND_KEYS}
                             if settings["sampling"] == "mu_bounded" else None),
            })
    return records


def _load_class(paths) -> ReducedSample:
    """The sample of one class's reduced files, read in the columns it uses only. Their concatenated
    frame is released on return."""
    return ReducedSample.from_frame(load_reduced(paths, columns=list(SAMPLE_COLUMNS)))


def _load_samples(files) -> dict[str, ReducedSample]:
    """One sample per class of `files` (as ``_reduced_files`` gives them), read one class at a time.

    Raises ValueError if a class's files hold rows of another class.
    """
    samples = {}
    for sn_class, paths in files.items():
        sample = _load_class(paths)
        if sample.sn_class != sn_class:
            raise ValueError(f"the files of class {sn_class} hold rows of class {sample.sn_class}: {paths}")
        samples[sn_class] = sample
        logger.info("%s: %d files, %d systems, %d kept", sn_class, len(paths), sample.n_total, len(sample.weight))
    return samples


def load_samples(reduced_dir) -> dict[str, ReducedSample]:
    """One sample per class from every ``*_reduced.parquet`` in `reduced_dir`, in order of class name.

    Every row of every seed of a class goes into its sample, since a rate divides by the number of all
    simulated systems. The classes are read one at a time, so only one class's frame is held at once,
    and only the columns a sample uses are read.

    Raises
    ------
    FileNotFoundError
        If the directory holds no reduced file.
    ValueError
        If a file is not named ``<class>_seed<n>_reduced.parquet``, if its number of rows differs from
        the ``num_samples`` in its schema metadata, or if its rows are of another class than its name.
    """
    files = _reduced_files(reduced_dir)
    _file_records(files)  # the check that each file is complete
    return _load_samples(files)


def _row(result: StrategyResult) -> dict:
    return {name: getattr(result, name) for name in _RESULT_COLUMNS}


def _summed_ess(rates, esses) -> float:
    """The effective sample size of a sum of independent class estimates, ``(Σ r_k)² / Σ (r_k² / ess_k)``
    over the classes with a positive rate; NaN when no class has one."""
    terms = [(r, e) for r, e in zip(rates, esses) if r > 0]
    if not terms:
        return math.nan
    return sum(r for r, _ in terms) ** 2 / sum(r * r / e for r, e in terms)


def _sum_over_classes(results, kept_counts, rng) -> dict:
    """The ``sn_class == "all"`` row of one strategy from its per-class results.

    Rates and yields are summed and their errors added in quadrature; each effective sample size is
    the exact value for the sum (see ``_summed_ess``), ``n_identified`` is summed and ``top_share`` is
    the largest share of the summed rate that a single system carries. `kept_counts` gives each class's
    number of kept systems: a class's ``dt_groups`` are offset by those of the classes before it, so
    that systems of different classes never share a label in the bootstrap of the Δt_disc quantiles.
    The quantiles of the spectroscopic sample (weights ``dt_weights * dt_eps``) are pooled in the same
    way, and their bootstrap draws from `rng` after that of the other quantiles.
    """
    row = {name: getattr(results[0], name) for name in _STRATEGY_FIELDS}
    row["sn_class"] = "all"
    row["n_total"] = sum(r.n_total for r in results)
    for name in _RATES + _YIELDS:  # a yield is NaN, like each class's, for a strategy that does not use the budget
        row[name] = sum(getattr(r, name) for r in results)
        row[f"{name}_se"] = math.sqrt(sum(getattr(r, f"{name}_se") ** 2 for r in results))
    for name, ess in _ESS.items():
        row[ess] = _summed_ess([getattr(r, name) for r in results], [getattr(r, ess) for r in results])
    row["n_identified"] = sum(r.n_identified for r in results)
    total = row["rate"]
    row["top_share"] = max(r.top_share * r.rate for r in results if r.rate > 0) / total if total > 0 else math.nan
    offsets = np.cumsum([0, *kept_counts[:-1]])
    values = np.concatenate([r.dt_values for r in results])
    weights = np.concatenate([r.dt_weights for r in results])
    groups = np.concatenate([r.dt_groups + offset for r, offset in zip(results, offsets)])
    for name, q in zip(_DT_COLUMNS, DT_QUANTILES):
        row[name] = weighted_quantile(values, weights, q)
    errors = weighted_quantile_errors(values, weights, DT_QUANTILES, rng, groups=groups)
    for name, error in zip(_DT_COLUMNS, errors):
        row[f"{name}_se"] = error
    spec_weights = np.concatenate([r.dt_weights * r.dt_eps for r in results])
    for name, q in zip(_DT_SPEC_COLUMNS, DT_QUANTILES):
        row[name] = weighted_quantile(values, spec_weights, q)
    errors = weighted_quantile_errors(values, spec_weights, DT_QUANTILES, rng, groups=groups)
    for name, error in zip(_DT_SPEC_COLUMNS, errors):
        row[f"{name}_se"] = error
    return row


def _class_rng(seed, sn_class) -> np.random.Generator:
    """The generator of `sn_class`, created afresh for every strategy (see ``build_table``)."""
    return np.random.default_rng([seed, SN_CLASSES.index(sn_class)])


def _sum_rng(seed) -> np.random.Generator:
    """The generator of the bootstrap of the ``"all"`` row, created afresh for every strategy."""
    return np.random.default_rng([seed, len(SN_CLASSES)])


def _contributions(result, n_kept) -> dict[str, np.ndarray]:
    """Each kept system's contribution to the identification, before-peak, spectroscopic and spectroscopic
    before-peak rates of `result`, over SR_PER_1000_DEG2: its weight times its probability (times its
    spectroscopic efficiency for the last two), over the class's number of systems."""
    before_peak = result.dt_values > 0
    spec_weights = result.dt_weights * result.dt_eps
    return {
        "rate": np.bincount(result.dt_groups, weights=result.dt_weights, minlength=n_kept),
        "rate_before_peak": np.bincount(result.dt_groups[before_peak], weights=result.dt_weights[before_peak],
                                        minlength=n_kept),
        "rate_spec": np.bincount(result.dt_groups, weights=spec_weights, minlength=n_kept),
        "rate_spec_before_peak": np.bincount(result.dt_groups[before_peak], weights=spec_weights[before_peak],
                                             minlength=n_kept),
    }


def _rows(results, reference, seed, kept_counts, n_totals) -> list[dict]:
    """The rows of one strategy from its results per class: one per class, then their sum.

    `reference` holds the reference strategy's ``_contributions`` per class. Each row gets the ratio
    of its rates to the reference's for the same classes, with its paired error (``paired_ratio``).
    """
    rows = [_row(result) for result in results]
    rows.append(_sum_over_classes(results, kept_counts, _sum_rng(seed)))
    contributions = [_contributions(result, n_kept) for result, n_kept in zip(results, kept_counts)]
    for name, rel in (_RATIOS | _ADDED_RATIOS).items():
        alphas, betas = [c[name] for c in contributions], [c[name] for c in reference]
        for k, row in enumerate(rows[:-1]):
            row[rel], row[f"{rel}_se"] = paired_ratio(alphas[k:k + 1], betas[k:k + 1], n_totals[k:k + 1])
        rows[-1][rel], rows[-1][f"{rel}_se"] = paired_ratio(alphas, betas, n_totals)
    return rows


def _check_known(classes) -> None:
    """Raise ValueError for a class that is not in ``conditions.SN_CLASSES``."""
    unknown = sorted(set(classes) - set(SN_CLASSES))
    if unknown:
        raise ValueError(f"classes that are not in conditions.SN_CLASSES {SN_CLASSES}: {unknown}")


def build_table(samples, slices, *, seed, n_realisations=4, num_jobs=1, class_mag_shift=None,
                chunk_size=CHUNK_SIZE, cuts=Cuts()) -> pd.DataFrame:
    """One row per slice, strategy and class, and per slice and strategy a row for the classes summed.

    `slices` maps a slice name to its list of strategies. A strategy in several slices is evaluated
    once and gives the same rows in each. Every strategy is evaluated on a class with the same random
    stream, ``default_rng([seed, SN_CLASSES.index(sn_class)])`` created afresh for each (common random
    numbers): a system gets the same phase and the same standard-normal noise draws under every
    strategy, so differences between strategies are smooth, and a row depends neither on the other
    strategies or classes in the table nor on `num_jobs`, the number of threads evaluating
    strategies (the threads share the samples). The bootstrap of the ``"all"`` row uses
    ``default_rng([seed, len(SN_CLASSES)])``, also afresh for each strategy. `class_mag_shift` maps a
    class to the ``mag_shift`` of ``evaluate_strategy``.

    The reference strategy (``strategies.REFERENCE``) is evaluated first, whether or not it is in
    `slices` (it has rows only if it is): every row gets ``rate_rel``, ``rate_before_peak_rel``,
    ``rate_spec_rel`` and ``rate_spec_before_peak_rel``, the ratios of its identification, before-peak,
    spectroscopic and spectroscopic before-peak rates per area to the reference's for the same classes,
    and their paired errors over systems (``_se``), which use that both strategies see the same
    systems. The reference's own rows have ratio 1 and error 0; a ratio and its error are NaN where the
    reference's rate is 0.

    `chunk_size` is that of ``evaluate_strategy``; it fixes the order of the random draws. `cuts` are
    the detection and identification cuts every evaluation applies (default ``Cuts()``).

    Raises
    ------
    ValueError
        If `samples` is empty or holds a class that is not in ``conditions.SN_CLASSES``, `num_jobs` is
        less than 1 or `class_mag_shift` names a class that has no sample.
    """
    if not samples:
        raise ValueError("no samples to evaluate")
    _check_known(samples)
    if num_jobs < 1:
        raise ValueError(f"num_jobs must be at least 1, got {num_jobs}")
    mag_shifts = dict(class_mag_shift or {})
    missing = sorted(set(mag_shifts) - set(samples))
    if missing:
        raise ValueError(f"class_mag_shift names classes without a sample: {missing} (the classes: {sorted(samples)})")
    classes = sorted(samples)
    kept_counts = [len(samples[sn_class].weight) for sn_class in classes]
    n_totals = [samples[sn_class].n_total for sn_class in classes]
    strategies = list(dict.fromkeys(s for members in slices.values() for s in members))

    def results_of(strategy):
        return [evaluate_strategy(samples[sn_class], strategy, _class_rng(seed, sn_class),
                                  n_realisations=n_realisations, mag_shift=mag_shifts.get(sn_class, 0.0),
                                  chunk_size=chunk_size, cuts=cuts)
                for sn_class in classes]

    reference_results = results_of(REFERENCE)
    reference = [_contributions(result, n_kept) for result, n_kept in zip(reference_results, kept_counts)]
    logger.info("evaluated the reference strategy %s", REFERENCE.label())

    def evaluate(strategy):
        results = reference_results if strategy == REFERENCE else results_of(strategy)
        rows = _rows(results, reference, seed, kept_counts, n_totals)
        logger.info("evaluated %s", strategy.label())
        return rows

    if num_jobs > 1:
        with ThreadPoolExecutor(max_workers=num_jobs) as pool:
            rows = list(pool.map(evaluate, strategies))
    else:
        rows = list(map(evaluate, strategies))
    rows_of = dict(zip(strategies, rows))
    records = [{"slice": name, **row} for name, members in slices.items() for s in members for row in rows_of[s]]
    return pd.DataFrame(records, columns=COLUMNS)


def _count(text) -> int:
    """A whole number of at least 0, for --min-brighter-than-cut."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got {text!r}")
    return value


def _class_mag_shift(text) -> tuple[str, float]:
    sn_class, _, mag = text.partition("=")
    try:
        if not sn_class:
            raise ValueError
        return sn_class, float(mag)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected CLASS=MAG, got {text!r}") from None


def _git(*args) -> str | None:
    """The output of ``git <args>`` run in this package's directory, or None if git fails."""
    try:
        out = subprocess.run(["git", *args], cwd=_PACKAGE_DIR, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _code_version() -> dict:
    """This repository's commit and whether its tracked files are modified; None for both if this
    package is not in a git checkout that tracks it."""
    if _git("ls-files", "--error-unmatch", "__init__.py") is None:
        return {"commit": None, "dirty": None}
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"commit": _git("rev-parse", "HEAD") or None, "dirty": None if status is None else bool(status)}


def _reductions(records) -> dict[str, dict[str, list]]:
    """For each class, the distinct ``reduce_commit`` and ``faint_margin`` of its files, in order of
    seed; a warning is logged for a class whose files mix more than one."""
    reductions = {}
    for sn_class, files in records.items():
        reductions[sn_class] = {key: list(dict.fromkeys(f[key] for f in files)) for key in _REDUCTION_KEYS}
        for key, values in reductions[sn_class].items():
            if len(values) > 1:
                logger.warning("the reduced files of %s mix %d values of %s: %s", sn_class, len(values), key, values)
    return reductions


def _run_settings(records) -> dict[str, dict[str, list]]:
    """For each class, the distinct values of each run setting (``reduced_io.RUN_SETTING_DEFAULTS``) its
    files record, in order of seed; a file that records none has the setting's default."""
    return {sn_class: {key: list(dict.fromkeys(f[key] for f in files)) for key in RUN_SETTING_DEFAULTS}
            for sn_class, files in records.items()}


def _mixing_errors(settings) -> list[str]:
    """One message for each class whose files mix more than one value of a run setting: the simulations
    of such a class would be pooled into one sample although they draw different populations."""
    return [f"the reduced files of {sn_class} mix {key} values {values}: a class's files must share one"
            for sn_class, keys in sorted(settings.items()) for key, values in keys.items() if len(values) > 1]


def _distinct(values) -> list:
    """The distinct values, in order, compared as JSON (so that dicts can be compared too)."""
    return list({json.dumps(value, sort_keys=True): value for value in values}.values())


def _mu_bounds(records) -> dict[str, dict[str, list]]:
    """For each magnification-bounded class, the distinct values of each setting of the bound that its
    files record (``_BOUND_KEYS``), in order of seed."""
    bounds = {}
    for sn_class, files in records.items():
        bounded = [f["mu_bound"] for f in files if f["mu_bound"] is not None]
        if bounded:
            bounds[sn_class] = {key: _distinct(bound[key] for bound in bounded) for key in _BOUND_KEYS}
    return bounds


def _bound_errors(cuts, mag_shifts, bounds) -> tuple[list[str], dict[str, dict]]:
    """Check the cuts and the brightening shifts against the bound of each magnification-bounded class.

    A bounded sample holds only the source positions magnified enough for the system to pass the
    bound's absolute-magnitude cut and deepest depths with its margin, so it is valid only for what it
    was bounded for. A class is refused when ``cuts.m_cut`` is above (fainter than) the cut the bound
    used (the brightest its files record): a fainter cut could identify systems the sampling left out.
    It is refused too when ``cuts.min_brighter_than_cut`` is below 1, which switches the magnitude
    requirement off; any value of 1 or more only narrows what is identified, so the bound stays valid.
    A brightening shift is treated as the reduction's faint margin is (``_brightening_errors``): the
    margin that remains, the smallest ``mu_margin_mag`` the files record plus the shift, is logged, and
    below ``MIN_FAINT_MARGIN_MAG`` the class is refused. Files of one class with different margins are
    pooled without a refusal: each is an unbiased sample of the identifiable systems, and the smallest
    margin is the one a shift is checked against. A class is refused, too, when in some filter the
    current deepest stacked depth (``conditions.DEEPEST_DEPTH``) is deeper, by more than
    ``DEPTH_TOLERANCE_MAG``, than the shallowest depth its files record (``deepest_depth``): the
    strategies would then reach systems fainter than the bound was drawn for. A bounded file without
    the record of its bound (``m_cut``, ``mu_margin_mag`` or ``deepest_depth`` in every filter) cannot be
    checked and is refused.

    Returns the list of errors and, for the record, each bounded class's check: ``m_cut_recorded``,
    ``cuts_m_cut`` and ``min_brighter_than_cut``, ``deepest_depth_recorded`` (the shallowest recorded per filter) and
    ``deepest_depth_current``, and for a brightening shift ``mag_shift``, ``mu_margin_mag`` and
    ``margin_remaining``.
    """
    errors, checks = [], {}
    for sn_class, bound in sorted(bounds.items()):
        m_cuts = [m for m in bound["m_cut"] if m is not None]
        margins = [m for m in bound["mu_margin_mag"] if m is not None]
        depths = [d for d in bound["deepest_depth"] if isinstance(d, dict) and set(FILTERS) <= set(d)]
        if (len(m_cuts) < len(bound["m_cut"]) or len(margins) < len(bound["mu_margin_mag"])
                or len(depths) < len(bound["deepest_depth"])):
            errors.append(f"the magnification-bounded files of {sn_class} do not all record the m_cut, "
                          "mu_margin_mag and deepest_depth of their bound, so the evaluation cannot be checked "
                          "against it")
            continue
        recorded_depth = {f: min(float(d[f]) for d in depths) for f in FILTERS}
        check = {"m_cut_recorded": min(m_cuts), "cuts_m_cut": cuts.m_cut,
                 "min_brighter_than_cut": cuts.min_brighter_than_cut, "deepest_depth_recorded": recorded_depth,
                 "deepest_depth_current": dict(DEEPEST_DEPTH)}
        if cuts.min_brighter_than_cut < 1:
            errors.append(f"the cuts ask for {cuts.min_brighter_than_cut} detections brighter than the magnitude cut, "
                          f"which switches it off, but the magnification-bounded sample of {sn_class} was drawn for "
                          "systems that pass it: systems the bound left out could then be identified "
                          "(min_brighter_than_cut must be at least 1)")
        if cuts.m_cut > min(m_cuts):
            errors.append(f"the cuts' m_cut of {cuts.m_cut:g} is fainter than the m_cut of {min(m_cuts):g} that the "
                          f"magnification-bounded sample of {sn_class} was drawn for: systems the bound left out "
                          "could then be identified")
        for f in FILTERS:
            if DEEPEST_DEPTH[f] > recorded_depth[f] + DEPTH_TOLERANCE_MAG:
                errors.append(f"the deepest stacked depth in {f} is now {DEEPEST_DEPTH[f]:.4f} mag, deeper than the "
                              f"{recorded_depth[f]:.4f} mag that the magnification-bounded sample of {sn_class} was "
                              "drawn for: systems the bound left out could then be detected")
        shift = mag_shifts.get(sn_class, 0.0)
        if shift < 0:
            remaining = min(margins) + shift
            logger.warning("%s is made %.2f mag brighter: %.2f mag of the margin of %.2f mag of its magnification "
                           "bound remains", sn_class, -shift, remaining, min(margins))
            check |= {"mag_shift": shift, "mu_margin_mag": min(margins), "margin_remaining": remaining}
            if remaining < MIN_FAINT_MARGIN_MAG:
                errors.append(f"--class-mag-shift {sn_class}={shift:g} leaves {remaining:.2f} mag of the margin of "
                              f"{min(margins):g} mag of its magnification bound, less than {MIN_FAINT_MARGIN_MAG} "
                              "mag: systems the bound left out could then be identified")
        checks[sn_class] = check
    return errors, checks


def _brightening_errors(mag_shifts, reductions) -> list[str]:
    """Check each brightening shift against the faint margin of its class's reduction.

    The reduction kept the systems brighter than the deepest depth plus its faint margin, so a class
    made brighter by more than that margin less ``MIN_FAINT_MARGIN_MAG`` could gain detectable systems
    that were dropped. A warning gives the margin that remains (the smallest the class's files record,
    plus the shift); the result lists the classes for which it is below ``MIN_FAINT_MARGIN_MAG``.
    """
    errors = []
    for sn_class, shift in sorted(mag_shifts.items()):
        if shift >= 0:
            continue
        margins = [m for m in reductions[sn_class]["faint_margin"] if m is not None]
        if not margins:
            logger.warning("%s is made %.2f mag brighter, but its files record no faint margin: the margin that "
                           "remains cannot be checked", sn_class, -shift)
            continue
        remaining = min(margins) + shift
        logger.warning("%s is made %.2f mag brighter: %.2f mag of the reduction's faint margin of %.2f mag remains",
                       sn_class, -shift, remaining, min(margins))
        if remaining < MIN_FAINT_MARGIN_MAG:
            errors.append(f"--class-mag-shift {sn_class}={shift:g} leaves {remaining:.2f} mag of the faint margin "
                          f"of {min(margins):g} mag, less than {MIN_FAINT_MARGIN_MAG} mag: systems the reduction "
                          "dropped could then be detectable")
    return errors


def _write_meta(out, meta) -> None:
    (out / "report_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def main(argv=None):
    available = named_slices()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--reduced", required=True, type=Path, help="directory of *_reduced.parquet files")
    parser.add_argument("--out", required=True, type=Path, help="directory to write the table into")
    parser.add_argument("--seed", required=True, type=int)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--slices", nargs="+", choices=list(available),
                       help="named slices (default: all); they are evaluated in the standard order of these "
                            "choices, whatever order they are typed in")
    which.add_argument("--full-grid", action="store_true", help="every strategy of the grid, as the slice 'grid'")
    parser.add_argument("--n-realisations", type=int, default=4, help="realisations of each system's phase and noise")
    parser.add_argument("--num-jobs", type=int, default=1, help="threads evaluating strategies")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="systems evaluated at once by a thread; it fixes the random draws (default: %(default)s)")
    parser.add_argument("--min-brighter-than-cut", type=_count, default=None, metavar="N",
                        help="detections brighter than the absolute-magnitude cut needed for an identification "
                             f"(default: {Cuts().min_brighter_than_cut}, the default of identify.Cuts; 0 switches "
                             "the magnitude requirement off)")
    parser.add_argument("--class-mag-shift", type=_class_mag_shift, action="append", default=[], metavar="CLASS=MAG",
                        help="make a class fainter by MAG magnitudes (brighter if negative); repeatable")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Everything that can be checked is checked before a sample is loaded.
    for option in ("n_realisations", "num_jobs", "chunk_size"):
        if getattr(args, option) < 1:
            parser.error(f"--{option.replace('_', '-')} must be at least 1, got {getattr(args, option)}")
    files = _reduced_files(args.reduced)
    _check_known(files)
    mag_shifts = dict(args.class_mag_shift)
    without_files = sorted(set(mag_shifts) - set(files))
    if without_files:
        parser.error(f"--class-mag-shift names classes without reduced files in {args.reduced}: {without_files}")
    records = _file_records(files)
    reductions = _reductions(records)
    settings = _run_settings(records)
    cuts = Cuts() if args.min_brighter_than_cut is None else Cuts(min_brighter_than_cut=args.min_brighter_than_cut)
    bounds = _mu_bounds(records)
    bound_errors, bound_checks = _bound_errors(cuts, mag_shifts, bounds)
    errors = _mixing_errors(settings) + _brightening_errors(mag_shifts, reductions) + bound_errors
    if errors:
        parser.error("; ".join(errors))
    missing_classes = [sn_class for sn_class in SN_CLASSES if sn_class not in files]
    if missing_classes:
        logger.warning("no reduced file for %s: the row of the classes summed leaves them out",
                       ", ".join(missing_classes))
    if args.full_grid:
        slices = {"grid": strategy_grid()}
    else:
        chosen = args.slices or list(available)
        slices = {name: strategies for name, strategies in available.items() if name in chosen}

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {
        **vars(args),
        "reduced": str(args.reduced),
        "out": str(args.out),
        "slices": list(slices),
        "class_mag_shift": mag_shifts,
        "classes": list(files),
        "missing_classes": missing_classes,
        "rows_per_class": {sn_class: sum(f["rows"] for f in class_files) for sn_class, class_files in records.items()},
        "files": {sn_class: [{key: f[key] for key in ("name", "seed", "rows")} for f in class_files]
                  for sn_class, class_files in records.items()},
        "reductions": reductions,
        "run_settings": settings,
        "mu_bounds": bounds,
        "mu_bound_checks": bound_checks,
        **_code_version(),
        "cuts": asdict(cuts),
        "numpy_version": np.__version__,
    }
    _write_meta(args.out, meta)  # written before evaluating, so that an interrupted run leaves its record

    samples = _load_samples(files)
    table = build_table(samples, slices, seed=args.seed, n_realisations=args.n_realisations, num_jobs=args.num_jobs,
                        class_mag_shift=mag_shifts, chunk_size=args.chunk_size, cuts=cuts)
    table.to_parquet(args.out / "strategy_table.parquet", index=False)
    table.to_csv(args.out / "strategy_table.csv", index=False)
    _write_meta(args.out, {**meta, "table_rows": len(table)})
    print(args.out)


if __name__ == "__main__":
    main()
