"""Record the fixed-seed draws of the simulation graph, as the code at commit 5359725 drew them.

This script wrote ``draws_5359725.json`` next to it, run once at commit 5359725 (before the
recalibrated reddening, the second luminosity-function model and the magnification-bounded sampling
were added), from the repository root:

    PYTHONPATH=src python tests/data/record_draws.py

``tests/test_recorded_draws.py`` compares the draws of the current code, with every option at its
default, against that file. Running the script on later code would overwrite the record with that
code's draws, so it is kept only to show how the record was made.

For every class it records two graphs, each sampled with its own fixed generator:

- ``source``: the source alone (``build_snia_source`` or ``build_cc_source``) at a fixed redshift,
  reference epoch and position, five samples, with ``numpy.random.default_rng([100, class_index])``.
- ``model``: the whole lensed model of ``build_setup(sn_class)``, Milky Way dust and lens solve
  included, two samples, with ``numpy.random.default_rng([200, class_index])``.

Each is stored as the flattened graph state, ``"<node_label>.<parameter>"`` to a list with one entry
per sample.
"""

import json
from pathlib import Path

import numpy as np

from ztf_iv_forecasts.conditions import SN_CLASSES
from ztf_iv_forecasts.model import build_setup
from ztf_iv_forecasts.sources_cc import build_cc_source
from ztf_iv_forecasts.sources_ia import build_snia_source

SOURCE_SAMPLES = 5
MODEL_SAMPLES = 2
SOURCE_PARAMS = {"redshift": 0.3, "t0": 60300.0, "ra": 150.0, "dec": 20.0}


def flattened(state):
    """The graph state as ``"<node_label>.<parameter>"`` to plain JSON lists."""
    return {key: np.asarray(value).tolist() for key, value in sorted(state.to_dict().items())}


def source(sn_class):
    if sn_class == "Ia":
        return build_snia_source(**SOURCE_PARAMS)
    return build_cc_source(sn_class, **SOURCE_PARAMS)


def main():
    record = {"commit": "5359725", "source_params": SOURCE_PARAMS, "classes": {}}
    for index, sn_class in enumerate(SN_CLASSES):
        src = source(sn_class).sample_parameters(num_samples=SOURCE_SAMPLES,
                                                 rng_info=np.random.default_rng([100, index]))
        model = build_setup(sn_class).model.sample_parameters(num_samples=MODEL_SAMPLES,
                                                              rng_info=np.random.default_rng([200, index]))
        record["classes"][sn_class] = {"source": flattened(src), "model": flattened(model)}
        print(sn_class, "recorded")
    out = Path(__file__).with_name("draws_5359725.json")
    out.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main()
