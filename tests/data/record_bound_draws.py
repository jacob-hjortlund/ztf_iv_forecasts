"""Record the fixed-seed draws of the magnification bound, as the code at commit 7bc4716 drew them.

This script wrote ``bound_draws_7bc4716.json`` next to it, run once at commit 7bc4716 (before the margin
of the bound became a run option), from the repository root:

    PYTHONPATH=src python tests/data/record_bound_draws.py

``tests/test_recorded_draws.py`` compares the draws of the current code, with the default margin,
against that file. The script refuses to write unless the git HEAD of the checkout that holds the
imported ``ztf_iv_forecasts`` package is commit 7bc4716 (the full commit is compared) and that checkout
has no modified tracked files, since on any other code it would overwrite the record with that code's
draws.

For SN Ia (``vincenzi21``) and IIn (``goldstein19``) it records the graph of a magnification-bounded
setup up to its bound node (the source, the lens redshift, the unlensed peak magnitudes and the node
``mu_bound`` with ``mu_need``, ``mu_min`` and ``estimate_mc_area``), which needs no lens solve: five
samples, with ``numpy.random.default_rng([300, class_index])``, as the flattened graph state.
"""

import json
from pathlib import Path

import numpy as np

from ztf_iv_forecasts.conditions import SN_CLASSES
from ztf_iv_forecasts.model import build_setup
from ztf_iv_forecasts.simulate import _dirty, git_head

# The commit whose draws the record holds.
RECORD_COMMIT = "7bc4716eb3750c144992b29e7436ff6eefe7eaa6"
SAMPLES = 5
CASES = {"Ia": "vincenzi21", "IIn": "goldstein19"}


def bound_node(setup):
    """The ``mu_bound`` node of a bounded setup."""
    return setup.model.setters["macro_magnifications"].dependency.setters["mu_min"].dependency


def main():
    head, dirty = git_head(), _dirty()
    if head != RECORD_COMMIT or dirty is not False:
        raise SystemExit(
            f"refusing to write bound_draws_7bc4716.json: the ztf_iv_forecasts package imported here is at commit "
            f"{head} (modified tracked files: {dirty}), not at a clean {RECORD_COMMIT}. The record holds the draws "
            "of the code at that commit, which the tests compare later code against."
        )
    record = {"commit": "7bc4716", "classes": {}}
    for sn_class, lf_model in CASES.items():
        setup = build_setup(sn_class, lf_model=lf_model, mu_bounded=True)
        state = bound_node(setup).sample_parameters(
            num_samples=SAMPLES, rng_info=np.random.default_rng([300, SN_CLASSES.index(sn_class)]))
        record["classes"][sn_class] = {
            "lf_model": lf_model,
            "state": {key: np.asarray(value).tolist() for key, value in sorted(state.to_dict().items())},
        }
        print(sn_class, "recorded")
    out = Path(__file__).with_name("bound_draws_7bc4716.json")
    out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
