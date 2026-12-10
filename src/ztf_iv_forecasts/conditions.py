"""Fixed ZTF observing conditions and supernova classes shared by every stage of the pipeline.

This module imports nothing from the simulation side, so the post-processing can use it.
"""

import math

FILTERS = ("g", "r", "i")
DEPTH_5SIGMA = {"g": 20.88, "r": 20.65, "i": 20.52}
ZERO_POINT = {"g": 26.20, "r": 26.17, "i": 25.70}
GAIN = 6.2
MAX_EXPOSURES = 4
AB_ZP_NJY = 31.4

# The deepest 5-sigma depth any strategy reaches in each filter: MAX_EXPOSURES stacked exposures. The
# reduction keeps the systems brighter than it plus a faint margin, the pilot summary counts as bright
# the systems brighter than it, and the magnification-bounded sampling bounds by it.
DEEPEST_DEPTH = {f: DEPTH_5SIGMA[f] + 1.25 * math.log10(MAX_EXPOSURES) for f in FILTERS}
# The absolute-magnitude cut of the identification: a detection with m - distmod(z_lens) < M_CUT. The
# default of identify.Cuts, the pilot summary's bright systems and the magnification bound use it.
M_CUT = -20.5
# The smallest margin (mag) kept between a limit and what is left out because it is fainter: the
# smallest margin a magnification bound may have (magnification_bound), and the smallest that the
# report accepts of the reduction's faint margin or of a bound's margin after a brightening
# --class-mag-shift. It protects against noise at the detection and magnitude limits, which in the
# pilot needs about 0.2 mag (no identified SN Ia had a total magnification below 0.83 of its needed one).
MIN_MARGIN_MAG = 0.5

# The time of each filter's epoch within a night, in days.
NIGHT_FRACTION = {"g": 0.30, "r": 0.32, "i": 0.34}

CC_CLASSES = ("II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")
SN_CLASSES = ("Ia",) + CC_CLASSES

# The luminosity-function models of the core-collapse classes, chosen by name for a run (see
# sources_cc.py): "vincenzi21" calibrates every class to the Li et al. 2011 functions in Bessell R after
# host dust as Vincenzi et al. 2021 do; "goldstein19", the default (the author's choice of 10 December
# 2026), draws each class's peak Bessell B magnitude before host dust from the Gaussian functions of
# Goldstein et al. 2019. SN Ia ignores it.
LF_MODELS = ("vincenzi21", "goldstein19")
DEFAULT_LF_MODEL = "goldstein19"
# The model of a run whose record has no lf_model: it was made before the option existed, when
# "vincenzi21" was the only model. This is not the default of a new run (DEFAULT_LF_MODEL); the
# reduction, the report and the pilot summary use it to fill in a missing key
# (reduced_io.RUN_SETTING_DEFAULTS).
LEGACY_LF_MODEL = "vincenzi21"

# How a run draws the source position of each lens system: "caustic", uniformly inside the caustics;
# "mu_bounded", the default (the author's choice of 10 December 2026; model.build_setup's mu_bounded),
# uniformly where the total magnification is at least a minimum set per system from the supernova's
# unlensed brightness (see magnification_bound.py), or inside the caustics for a system whose minimum
# would be too low.
SAMPLING_MODES = ("caustic", "mu_bounded")
# The sampling of a run whose record has no sampling: it was made before the option existed, when every
# source position was drawn inside the caustics. This is not the default of a new run; the reduction,
# the report and the pilot summary use it to fill in a missing key (reduced_io.RUN_SETTING_DEFAULTS).
LEGACY_SAMPLING = "caustic"

SR_PER_1000_DEG2 = 1000 * (math.pi / 180) ** 2
