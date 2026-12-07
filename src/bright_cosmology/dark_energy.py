"""
Dark-energy (DE) models that CLASS does not have, written as functions of redshift.

Author: Andrea Cozzumbo, Rodrigo Calderón
Email: andrea.cozzumbo@gssi.it, calderon@fzu.cz

If you use it, please cite
    Cozzumbo et al., "Model-independent cosmology with joint observations of gravitational
    waves and gamma-ray bursts", JCAP 05 (2025) 021
    https://iopscience.iop.org/article/10.1088/1475-7516/2025/05/021
    https://arxiv.org/abs/2411.02490

A model is described by
    f_DE(z) = rho_DE(z) / rho_DE(0),   with f_DE(0) = 1,
    w(z)    = p_DE / rho_DE = -1 + (1/3) d ln f_DE / d ln(1+z).
The background (H(z) and the distances) is computed from f_DE in code/cosmology.py.

To add a model, write its f_DE and w and add an entry to MODELS. The entry lists the
names of the model parameters, which are read from `Parameters` of the config file and passed
to f_DE and w as keyword arguments.
"""

from collections import namedtuple

import numpy as np

Model = namedtuple("Model", ["fde", "w", "params"])


# ---------------------------------------------------------------------------------------
# PEDE: Phenomenologically Emergent Dark Energy (Li & Shafieloo 2019, ApJL 883 L3)
#     f_DE(z) = 1 - tanh[log10(1+z)]
# DE is negligible in the past and grows to a cosmological constant in the future.
# No free parameters besides H0 and Omega_m.
# ---------------------------------------------------------------------------------------

def fde_pede(z):
    return 1 - np.tanh(np.log10(1 + np.asarray(z, dtype=float)))


def w_pede(z):
    return -1 - (1 + np.tanh(np.log10(1 + np.asarray(z, dtype=float)))) / (3 * np.log(10))


MODELS = {
    "PEDE": Model(fde=fde_pede, w=w_pede, params=()),
}


def get_model(name):
    """The entry of MODELS called `name`, with a readable error if there is none."""
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(
            f"No f_DE(z) for the cosmology '{name}'. Available: {', '.join(MODELS)}") from None


def fde(name, parameters=None):
    """f_DE(z) of the model `name`, as a function of z only, with its parameters fixed to
    the values of `parameters` (the `Parameters` of the config file)."""
    model = get_model(name)
    kwargs = {p: (parameters or {})[p] for p in model.params}
    return lambda z: model.fde(z, **kwargs)


def w(name, parameters=None):
    """w(z) of the model `name`, as `fde` does for f_DE."""
    model = get_model(name)
    kwargs = {p: (parameters or {})[p] for p in model.params}
    return lambda z: model.w(z, **kwargs)
