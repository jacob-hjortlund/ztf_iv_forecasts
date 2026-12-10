"""With every option at its default, the simulation draws what it drew at commit 5359725.

``data/draws_5359725.json`` holds the flattened graph states that ``data/record_draws.py`` recorded at
that commit, with fixed generators: the source of each class alone, and the whole lensed model. The
only change since is the recalibrated Milky Way reddening, which is 0.86 times the SFD map value (the
E(B-V) of the dust node, and the ``ebv`` that the lensed model passes to its extinction effect).

How values are compared. Every parameter that a random node or numpy arithmetic produces must equal
the record exactly, and so must every integer, string, None and boolean anywhere: those are the draws
and the discrete outcomes. The one exception is the floating-point output of the lens solve, which
caustics computes with torch and which can differ in its last bits on another machine or after a torch
or caustics update while every random draw stays the same. A key is a solver output when it is one of
the lens system node's outputs (``OUTPUTS`` of the node that feeds the lensed model's
``macro_magnifications``), or a parameter of the lensed model linked to that node; where such a key
holds floats, it is compared with a relative tolerance of 1e-6 and an absolute tolerance of 1e-12 (for
values that are exactly zero, such as the first image's delay), with NaN equal to NaN.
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
SOLVER_RTOL, SOLVER_ATOL = 1e-6, 1e-12


def _flattened(state):
    """The graph state as ``"<node_label>.<parameter>"`` to arrays, which keep the types drawn."""
    return {key: np.asarray(value) for key, value in state.to_dict().items()}


def solver_keys(model):
    """The keys of the lens solve's outputs in the state of ``model`` (an ``UnresolvedStrongLensModel``):
    the lens system node's outputs, and the parameters of ``model`` linked to that node."""
    system = model.setters["macro_magnifications"].dependency
    keys = {f"{system.node_string}.{name}" for name in system.OUTPUTS}
    return keys | {f"{model.node_string}.{name}" for name, setter in model.setters.items()
                   if setter.dependency is system}


def _as_array(value):
    """The value as a float array where it is numeric (so that NaN equals NaN), else as an object array
    (so that None stays None and is not read as NaN)."""
    objects = np.asarray(value, dtype=object)
    if any(item is None or isinstance(item, str) for item in objects.ravel()):
        return objects
    return np.asarray(value, dtype=float)


def _assert_same_draws(got, recorded, recalibrated=(), solver=()):
    assert sorted(got) == sorted(recorded)                     # the same node labels and parameters
    for key, value in recorded.items():
        if key in recalibrated:
            np.testing.assert_allclose(got[key], 0.86 * np.asarray(value, dtype=float), rtol=1e-12, err_msg=key)
        elif key in solver and got[key].dtype.kind == "f":
            np.testing.assert_allclose(got[key], np.asarray(value, dtype=float), rtol=SOLVER_RTOL, atol=SOLVER_ATOL,
                                       err_msg=key)
        else:
            np.testing.assert_array_equal(_as_array(got[key].tolist()), _as_array(value), err_msg=key, strict=True)


def test_the_solver_outputs_are_the_lens_nodes_and_their_copies():
    keys = solver_keys(build_setup("Ia").model)
    assert {"system.area", "system.image_x", "system.source_x", "system.n_draws", "system.num_images",
            "lensed.macro_magnifications", "lensed.time_delays", "lensed.num_images"} <= keys
    assert not {"system.mu_min", "system.fov", "system.sie_q", "lensed.ra", "lensed.t0", "lensed.ebv"} & keys


@pytest.mark.parametrize("sn_class", SN_CLASSES)
def test_a_source_draws_what_it_drew_at_5359725(sn_class):
    params = RECORD["source_params"]
    # The record was made with the only model there was then, vincenzi21.
    source = build_snia_source(**params) if sn_class == "Ia" else build_cc_source(sn_class, lf_model="vincenzi21",
                                                                                  **params)
    index = SN_CLASSES.index(sn_class)
    state = source.sample_parameters(num_samples=5, rng_info=np.random.default_rng([100, index]))
    _assert_same_draws(_flattened(state), RECORD["classes"][sn_class]["source"])


@pytest.mark.slow
@pytest.mark.parametrize("sn_class", SN_CLASSES)
def test_the_lensed_model_draws_what_it_drew_at_5359725_but_for_the_reddening(sn_class):
    index = SN_CLASSES.index(sn_class)
    # The only model and the only sampling when the record was made.
    model = build_setup(sn_class, lf_model="vincenzi21", mu_bounded=False).model
    state = model.sample_parameters(num_samples=2, rng_info=np.random.default_rng([200, index]))
    _assert_same_draws(_flattened(state), RECORD["classes"][sn_class]["model"], RECALIBRATED, solver_keys(model))


def test_only_the_solvers_floats_are_compared_with_a_tolerance():
    recorded = {"system.area": [0.5, 0.25], "system.num_images": [2, 4], "sigma.sigma_vd": [180.0, 220.0],
                "system.time_delays": [[0.0, 3.0], [0.0, np.nan]]}
    solver = {"system.area", "system.num_images", "system.time_delays"}

    def got(**changes):
        state = {key: np.asarray(value) for key, value in recorded.items()}
        return state | {key: np.asarray(value) for key, value in changes.items()}

    _assert_same_draws(got(**{"system.area": [0.5 * (1 + 1e-9), 0.25], "system.time_delays": [[0.0, 3.000000001],
                                                                                                [0.0, np.nan]]}),
                       recorded, solver=solver)
    with pytest.raises(AssertionError):                        # beyond the tolerance
        _assert_same_draws(got(**{"system.area": [0.5 * (1 + 1e-5), 0.25]}), recorded, solver=solver)
    with pytest.raises(AssertionError):                        # an integer of the solve must be exact
        _assert_same_draws(got(**{"system.num_images": [2, 3]}), recorded, solver=solver)
    with pytest.raises(AssertionError):                        # a drawn value must be exact
        _assert_same_draws(got(**{"sigma.sigma_vd": [180.0 * (1 + 1e-12), 220.0]}), recorded, solver=solver)


def test_the_recording_script_refuses_to_overwrite_the_record_from_later_code():
    import importlib.util

    script = Path(__file__).parent / "data" / "record_draws.py"
    spec = importlib.util.spec_from_file_location("record_draws", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record = script.with_name("draws_5359725.json")
    before = record.read_bytes()
    with pytest.raises(SystemExit, match="refusing to write draws_5359725.json.*not 53597255698a"):
        module.main()
    assert record.read_bytes() == before


BOUND_RECORD = json.loads((Path(__file__).parent / "data" / "bound_draws_7bc4716.json").read_text())


@pytest.mark.parametrize("sn_class", sorted(BOUND_RECORD["classes"]))
def test_a_bounded_setup_with_a_margin_of_1_5_mag_draws_what_it_drew_at_7bc4716(sn_class):
    """The graph of a bounded setup up to its bound node, recorded by ``data/record_bound_draws.py`` before
    the margin became a run option, when it was 1.5 mag; no lens solve, so every value must be equal."""
    recorded = BOUND_RECORD["classes"][sn_class]
    setup = build_setup(sn_class, lf_model=recorded["lf_model"], mu_bounded=True, mu_margin_mag=1.5)
    bound = setup.model.setters["macro_magnifications"].dependency.setters["mu_min"].dependency
    state = bound.sample_parameters(num_samples=5, rng_info=np.random.default_rng([300, SN_CLASSES.index(sn_class)]))
    _assert_same_draws(_flattened(state), recorded["state"])


def test_the_bound_recording_script_refuses_to_overwrite_its_record_from_later_code():
    import importlib.util

    script = Path(__file__).parent / "data" / "record_bound_draws.py"
    spec = importlib.util.spec_from_file_location("record_bound_draws", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    record = script.with_name("bound_draws_7bc4716.json")
    before = record.read_bytes()
    with pytest.raises(SystemExit, match="refusing to write bound_draws_7bc4716.json"):
        module.main()
    assert record.read_bytes() == before
