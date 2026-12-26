"""Physical constants.

These are never tunable.  ``fingerprint()`` is stored with every experiment and
``verify()`` is called before every research batch, so a run made with altered
constants cannot be mistaken for a legitimate one.
"""
from __future__ import annotations

import hashlib

G = 9.80665          # m s-2      standard gravity
RD = 287.0428        # J kg-1 K-1 dry air (AMS Glossary / WMO)
RV = 461.5231        # J kg-1 K-1 water vapour
CPD = 1005.7         # J kg-1 K-1 dry air at constant pressure (Emanuel 1994)
CPV = 1870.0         # J kg-1 K-1 water vapour
CL = 4190.0          # J kg-1 K-1 liquid water
CI = 2106.0          # J kg-1 K-1 ice
T0 = 273.15          # K          ice point
LV0 = 2.501e6        # J kg-1     vaporisation at 0 degC
LF0 = 3.337e5        # J kg-1     fusion at 0 degC
LS0 = LV0 + LF0      # J kg-1     sublimation at 0 degC
P00 = 1.0e5          # Pa         reference pressure
SIGMA = 5.670374e-8  # W m-2 K-4  Stefan-Boltzmann
S0 = 1361.0          # W m-2      total solar irradiance
RHO_W = 1000.0       # kg m-3
RHO_I = 917.0        # kg m-3
KARMAN = 0.4
OMEGA = 7.2921e-5    # s-1
EPS = RD / RV

_NAMES = ("G", "RD", "RV", "CPD", "CPV", "CL", "CI", "T0", "LV0", "LF0", "LS0",
          "P00", "SIGMA", "S0", "RHO_W", "RHO_I", "KARMAN", "OMEGA", "EPS")


def fingerprint() -> str:
    text = ";".join(f"{n}={globals()[n]!r}" for n in _NAMES)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


_EXPECTED = "c4ad1e420bd21aed"


def verify() -> None:
    fp = fingerprint()
    if fp != _EXPECTED:
        raise RuntimeError(
            f"Physical constants were modified (fingerprint {fp}, expected {_EXPECTED}). "
            "Research runs are refused: constants are not tunable parameters.")
