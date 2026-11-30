"""eccsur: fast surrogates for eccentric binary-black-hole waveforms (TEOBResumS-Dalí)."""

from .dataset import WaveformSet, generate_set, time_grid
from .eccentricity import measure as measure_eccentricity
from .generators import Waveform, generate, teob_available, teob_dali, toy_newtonian
from .metrics import aligo_psd_analytic, l2_error, mismatch_psd, mismatch_white
from .reduced_basis import SVDBasis
from .sampling import ParamSpace
from .surrogate import Surrogate
from .validate import validate

__version__ = "0.2.0"

__all__ = [
    "ParamSpace", "SVDBasis", "Surrogate", "Waveform", "WaveformSet",
    "aligo_psd_analytic", "generate", "generate_set", "l2_error", "measure_eccentricity", "mismatch_psd",
    "mismatch_white", "teob_available", "teob_dali", "time_grid", "toy_newtonian", "validate",
]
