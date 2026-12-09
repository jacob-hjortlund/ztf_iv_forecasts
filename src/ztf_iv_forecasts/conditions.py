"""Fixed ZTF observing conditions shared by every stage of the pipeline."""

FILTERS = ("g", "r", "i")
DEPTH_5SIGMA = {"g": 20.88, "r": 20.65, "i": 20.52}
ZERO_POINT = {"g": 26.20, "r": 26.17, "i": 25.70}
GAIN = 6.2
MAX_EXPOSURES = 4
AB_ZP_NJY = 31.4
