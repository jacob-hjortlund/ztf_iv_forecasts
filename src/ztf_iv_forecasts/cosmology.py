"""Single cosmology for population sampling, distances and caustics lensing."""

import astropy.units as u
import numpy as np
from astropy.cosmology import FlatLambdaCDM, default_cosmology

_REFERENCE = default_cosmology.get()
COSMO = FlatLambdaCDM(H0=_REFERENCE.H0, Om0=_REFERENCE.Om0, name="ztf_iv_forecasts")

# Literature densities quoted for H0 = 70 are multiplied by this factor.
H70_SCALE = float((COSMO.h / 0.7) ** 3)


def dvc_dz_per_sr(z):
    """Differential comoving volume dV_c/dz in Mpc^3 sr^-1."""
    return np.asarray(COSMO.differential_comoving_volume(z).to_value(u.Mpc**3 / u.sr))


def vc_per_sr(z):
    """Comoving volume out to z divided by 4 pi, in Mpc^3 sr^-1."""
    return np.asarray(COSMO.comoving_volume(z).to_value(u.Mpc**3)) / (4.0 * np.pi)


def distmod(z):
    """Distance modulus in mag."""
    return np.asarray(COSMO.distmod(z).to_value(u.mag))


def caustics_cosmology(name: str = "cosmo"):
    """The same flat LambdaCDM as COSMO, as a ``caustics.FlatLambdaCDM``.

    caustics (and with it torch) is imported here, not at the top, so that the distances above
    can be used without them.
    """
    import caustics

    return caustics.FlatLambdaCDM(
        h0=COSMO.h,
        critical_density_0=COSMO.critical_density0.to_value(u.Msun / u.Mpc**3),
        Om0=COSMO.Om0,
        name=name,
    )
