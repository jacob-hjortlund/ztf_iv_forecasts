"""Sky positions away from the Galactic plane, and the Milky Way dust at those positions."""

import os
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from lightcurvelynx.astro_utils.dustmap import DustmapWrapper
from lightcurvelynx.effects.extinction import ExtinctionEffect
from lightcurvelynx.math_nodes.np_random import NumpyRandomFunc

B_MIN_DEG = 7.0
DEC_MIN_DEG = -31.0

_DEFAULT_DUSTMAPS_DIR = "/home/jacob/PhD/Projects/JOLTEON/lightcurvelynx/data/dustmaps"


def dustmaps_dir():
    """The directory holding the dust maps: ``$ZTF_IV_DUSTMAPS_DIR`` if set, else the default."""
    return Path(os.environ.get("ZTF_IV_DUSTMAPS_DIR", _DEFAULT_DUSTMAPS_DIR))


class SkyPositionSampler(NumpyRandomFunc):
    """Uniform (ra, dec) in degrees over the sphere where ``dec >= dec_min_deg`` and ``|b| >= b_min_deg``.

    Positions are drawn uniformly over the whole sphere and the rejected ones are redrawn,
    using only the generator passed as ``rng_info``.
    """

    def __init__(self, *, b_min_deg=B_MIN_DEG, dec_min_deg=DEC_MIN_DEG, **kwargs):
        self.b_min_deg = b_min_deg
        self.dec_min_deg = dec_min_deg
        # The uniform function is never used: compute() is overridden.
        super().__init__("uniform", outputs=["ra", "dec"], **kwargs)

    def _allowed(self, ra, dec):
        b = SkyCoord(ra * u.deg, dec * u.deg, frame="icrs").galactic.b.deg
        return (dec >= self.dec_min_deg) & (np.abs(b) >= self.b_min_deg)

    def compute(self, graph_state, rng_info=None, **kwargs):
        """Draw positions, redrawing the rejected ones until all are allowed.

        Returns ``(ra, dec)``: floats for one sample, arrays otherwise.
        """
        rng = rng_info if rng_info is not None else np.random.default_rng()

        n = graph_state.num_samples
        ra = np.zeros(n)
        dec = np.zeros(n)
        mask = np.full(n, False)
        while not mask.all():
            num_missing = int(np.sum(~mask))
            new_ra = np.degrees(rng.uniform(0.0, 2.0 * np.pi, size=num_missing))
            new_dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=num_missing)))
            ra[~mask] = new_ra
            dec[~mask] = new_dec
            mask[~mask] = self._allowed(new_ra, new_dec)

        if n == 1:
            ra = ra[0]
            dec = dec[0]
        graph_state.set(self.node_string, "ra", ra)
        graph_state.set(self.node_string, "dec", dec)
        return (ra, dec)


class LazySFDQuery:
    """An SFD dust-map query that loads the maps on first use in each process.

    It pickles as its ``data_dir`` only, so the loaded maps are not shipped to workers.
    The maps are never downloaded: if they are missing, ``query`` raises FileNotFoundError.
    """

    def __init__(self, data_dir=None):
        self.data_dir = str(dustmaps_dir() if data_dir is None else data_dir)
        self._sfd = None

    def __getstate__(self):
        return {"data_dir": self.data_dir}

    def __setstate__(self, state):
        self.data_dir = state["data_dir"]
        self._sfd = None

    def query(self, coords):
        if self._sfd is None:
            import dustmaps.config
            import dustmaps.sfd

            sfd_dir = Path(self.data_dir) / "sfd"
            missing = [
                name
                for name in ("SFD_dust_4096_ngp.fits", "SFD_dust_4096_sgp.fits")
                if not (sfd_dir / name).is_file()
            ]
            if missing:
                raise FileNotFoundError(f"SFD dust maps {missing} not found in {sfd_dir}; they are not downloaded.")
            dustmaps.config.config["data_dir"] = self.data_dir
            self._sfd = dustmaps.sfd.SFDQuery()
        return self._sfd.query(coords)


def milky_way_dust(ra, dec):
    """The E(B-V) node (label ``mw_ebv``, output ``ebv``) and the observer-frame extinction effect."""
    node = DustmapWrapper(LazySFDQuery(), ra=ra, dec=dec, node_label="mw_ebv")
    effect = ExtinctionEffect("fitzpatrick99", ebv=node, frame="observer", r_v=3.1, backend="extinction")
    return node, effect
