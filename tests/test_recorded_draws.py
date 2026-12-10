"""With every option at its default, the simulation draws what it drew at commit 5359725.

``data/draws_5359725.json`` holds the flattened graph states that ``data/record_draws.py`` recorded at
that commit, with fixed generators: the source of each class alone, and the whole lensed model. The
only change since is the recalibrated Milky Way reddening, which is 0.86 times the SFD map value (the
E(B-V) of the dust node, and the ``ebv`` that the lensed model passes to its extinction effect).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ztf_iv_forecasts.conditions import SN_CLASSES
from ztf_iv_forecasts.model import build_setup
from ztf_iv_forecasts.sources_cc import build_cc_source
from ztf_iv_forecasts.sources_ia import build_snia_source

RECORD = json.loads((Path(__file__).parent / "data" / "draws_5359725.json").read_text())
# The parameters that hold the Milky Way E(B-V), recalibrated since the record was made.
RECALIBRATED = ("mw_ebv.ebv", "lensed.ebv")


def _flattened(state):
    return {key: np.asarray(value).tolist() for key, value in state.to_dict().items()}


def _as_array(value):
    """The value as a float array where it is numeric (so that NaN equals NaN), else as an object array
    (so that None stays None and is not read as NaN)."""
    objects = np.asarray(value, dtype=object)
    if any(item is None or isinstance(item, str) for item in objects.ravel()):
        return objects
    return np.asarray(value, dtype=float)


def _assert_same_draws(got, recorded, recalibrated=()):
    assert sorted(got) == sorted(recorded)                     # the same node labels and parameters
    for key, value in recorded.items():
        if key in recalibrated:
            np.testing.assert_allclose(got[key], 0.86 * np.asarray(value, dtype=float), rtol=1e-12, err_msg=key)
        else:
            np.testing.assert_array_equal(_as_array(got[key]), _as_array(value), err_msg=key, strict=True)


@pytest.mark.parametrize("sn_class", SN_CLASSES)
def test_a_source_draws_what_it_drew_at_5359725(sn_class):
    params = RECORD["source_params"]
    source = build_snia_source(**params) if sn_class == "Ia" else build_cc_source(sn_class, **params)
    index = SN_CLASSES.index(sn_class)
    state = source.sample_parameters(num_samples=5, rng_info=np.random.default_rng([100, index]))
    _assert_same_draws(_flattened(state), RECORD["classes"][sn_class]["source"])


@pytest.mark.slow
@pytest.mark.parametrize("sn_class", SN_CLASSES)
def test_the_lensed_model_draws_what_it_drew_at_5359725_but_for_the_reddening(sn_class):
    index = SN_CLASSES.index(sn_class)
    state = build_setup(sn_class).model.sample_parameters(num_samples=2, rng_info=np.random.default_rng([200, index]))
    _assert_same_draws(_flattened(state), RECORD["classes"][sn_class]["model"], RECALIBRATED)
