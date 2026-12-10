import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"


def test_the_post_processing_imports_leave_out_the_simulation_libraries():
    code = (
        "import sys\n"
        "import ztf_iv_forecasts.conditions, ztf_iv_forecasts.cosmology, ztf_iv_forecasts.reduced_io, ztf_iv_forecasts.noise, ztf_iv_forecasts.strategies, ztf_iv_forecasts.identify, ztf_iv_forecasts.rates, ztf_iv_forecasts.report, ztf_iv_forecasts.figures, ztf_iv_forecasts.magnification_bound, ztf_iv_forecasts.pilot_report\n"
        "print(sorted(m for m in ('torch', 'caustics', 'lightcurvelynx', 'sncosmo') if m in sys.modules))\n"
    )
    env = os.environ | {"PYTHONPATH": str(SRC)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_the_moved_names_are_still_exposed_where_they_were():
    from ztf_iv_forecasts import conditions, model, reduce, reduced_io, sources_cc, survey, weights

    assert model.SN_CLASSES is conditions.SN_CLASSES == ("Ia", "II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")
    assert sources_cc.CC_CLASSES is conditions.CC_CLASSES
    assert weights.SR_PER_1000_DEG2 is conditions.SR_PER_1000_DEG2
    assert survey.NIGHT_FRACTION is conditions.NIGHT_FRACTION
    assert reduce.load_reduced is reduced_io.load_reduced
