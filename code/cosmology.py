import numpy as np
from scipy.interpolate import CubicSpline

from classy import Class

from bright_cosmology import dark_energy

C_KM_S = 299792.458

# Models computed by CLASS with its w0-wa fluid
CPL_MODELS = ('CPL', 'CPL*', 'DESI')

MODES = ('CLASS', 'fDE')


class FlatBackground:
    """
    Flat background with matter, radiation and a dark energy (DE) whose density
    f_DE(z) = rho_DE(z)/rho_DE(0) is a given function of redshift.

    Same method names and units as classy: distances in Mpc, Hubble in 1/Mpc. Radiation is
    the one of the CLASS defaults (T_cmb = 2.7255 K, 3.044 massless neutrinos).
    """

    def __init__(self, H0, Omega_m, fde, zmax=6.0, nz=3000):
        Omega_r = 2.47298e-5 * (1 + 3.044 * 7 / 8 * (4 / 11)**(4 / 3)) / (H0 / 100)**2
        z = np.linspace(0, zmax, nz)
        E2 = Omega_r * (1 + z)**4 + Omega_m * (1 + z)**3 + (1 - Omega_m - Omega_r) * fde(z)
        H_over_c = H0 / C_KM_S * np.sqrt(E2)
        self._H = CubicSpline(z, H_over_c, extrapolate=False)
        self._chi = CubicSpline(z, 1 / H_over_c, extrapolate=False).antiderivative()

    def Hubble(self, z):
        return float(self._H(z))

    def luminosity_distance(self, z):
        return float((1 + z) * self._chi(z))

    def angular_distance(self, z):
        return float(self._chi(z) / (1 + z))


def SetCosmology(cosmology, parameters, type='CLASS', settings=None):
    """
    Background of the fiducial cosmology, used to make the mock data.

    type = 'CLASS': computed by CLASS (classy). 'LCDM', the w0-wa models of CPL_MODELS
                    (CLASS fluid with fluid_equation_of_state = 'CLP') and 'non-minimal'
                    (hi_class only). `settings` are passed to CLASS.
    type = 'fDE'  : f_DE(z) of a model of bright_cosmology.dark_energy (e.g. 'PEDE'), and H(z)
                    and the distances computed from it by FlatBackground. No CLASS involved.
    """
    settings = settings or {}

    if type not in MODES:
        raise ValueError(f"Mode must be one of {MODES}, not '{type}'")

    if type == 'fDE':
        if cosmology not in dark_energy.MODELS:
            raise ValueError(
                f"Mode 'fDE' is for the models of bright_cosmology.dark_energy "
                f"({', '.join(dark_energy.MODELS)}), not '{cosmology}'")
        return FlatBackground(parameters['H0'], parameters['Omega_m'],
                              dark_energy.fde(cosmology, parameters))

    # From here on, type == 'CLASS'
    if cosmology in dark_energy.MODELS:
        raise ValueError(f"'{cosmology}' is not in CLASS: use Mode 'fDE'")

    if cosmology == 'LCDM':
        cosmo = Class()
        cosmo.set()
        cosmo.compute()
        return cosmo

    if cosmology in CPL_MODELS:
        # w(a) = w0 + wa (1-a). The fluid replaces the cosmological constant (Omega_Lambda = 0)
        # and fills what matter and radiation leave. Without Omega_Lambda = 0 CLASS would
        # keep Lambda as the DE and the fluid would be absent: w0 and wa would have no effect.
        cosmo = Class()
        cosmo.set({'Omega_Lambda': 0., 'fluid_equation_of_state': 'CLP'})
        cosmo.set(settings)
        cosmo.set({'Omega_m': parameters['Omega_m'], 'H0': parameters['H0']})
        cosmo.set({'w0_fld': parameters['w0'], 'wa_fld': parameters['wa']})
        cosmo.set({'output': 'tCl,pCl,mPk', 'modes': 's', 'lensing': 'no'})
        cosmo.compute()
        return cosmo

    # Modified gravity non-minimally coupled to a scalar field: ONLY WITH hi_class.
    if cosmology == 'non-minimal':
        cosmo = Class()
        cosmo.set(parameters)
        cosmo.set(settings)
        try:
            cosmo.compute()
        except Exception as e:
            raise RuntimeError(
                "The 'non-minimal' cosmology only works with hi_class, and `classy` must be the "
                "Python wrapper of hi_class. If you have installed standard CLASS (e.g. `pip install "
                "classy`) that is why this failed; otherwise see the hi_class error above.") from e
        return cosmo

    raise ValueError(f"The cosmology '{cosmology}' is not present in the analysis pipeline")
