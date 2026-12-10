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

# The time of each filter's epoch within a night, in days.
NIGHT_FRACTION = {"g": 0.30, "r": 0.32, "i": 0.34}

CC_CLASSES = ("II", "IIb", "IIn", "Ib", "Ic", "Ic-BL")
SN_CLASSES = ("Ia",) + CC_CLASSES

# The luminosity-function models of the core-collapse classes, chosen by name for a run (see
# sources_cc.py): "vincenzi21", the default, calibrates every class to the Li et al. 2011 functions in
# Bessell R after host dust as Vincenzi et al. 2021 do; "goldstein19" draws each class's peak Bessell B
# magnitude before host dust from the Gaussian functions of Goldstein et al. 2019. SN Ia ignores it.
LF_MODELS = ("vincenzi21", "goldstein19")
DEFAULT_LF_MODEL = LF_MODELS[0]

SR_PER_1000_DEG2 = 1000 * (math.pi / 180) ** 2
