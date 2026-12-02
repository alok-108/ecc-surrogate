"""eccsur: fast surrogates for eccentric binary-black-hole waveforms (TEOBResumS-Dalí)."""

from .adaptive import propose_points, refine_dataset
from .bilby_plugin import (
    eccsur_frequency_domain_source_model,
    eccsur_time_domain_source_model,
    make_bilby_waveform_generator,
)
from .dataset import WaveformSet, generate_set, time_grid
from .eccentricity import evolve_ecc_peters, measure as measure_eccentricity, measure_at_frequency
from .generators import Waveform, generate, teob_available, teob_dali, toy_newtonian
from .likelihood import FrequencyDomainLikelihood, RelativeBinningLikelihood, sample_posterior
from .measurability import (
    FisherResult,
    cutler_vallisneri_bias,
    distinguishability_threshold,
    fisher_analysis,
)
from .metrics import (
    DETECTORS,
    aligo_psd_analytic,
    aplus_psd,
    ce_psd,
    et_d_psd,
    get_psd,
    l2_error,
    mismatch_psd,
    mismatch_real_psd,
    mismatch_white,
)
from .modes import (
    DEFAULT_MODES,
    STANDARD_HIGHER_MODES,
    from_coorbital,
    k_to_mode,
    mode_to_k,
    parse_modes,
    spin_weighted_ylm,
    synthesize_polarizations,
    to_coorbital,
)
from .neural import FNOSurrogate, NeuralSurrogate, RandomFourierSurrogate, torch_available
from .reduced_basis import EmpiricalInterpolant, SVDBasis
from .sampling import ParamSpace, peters_flux_enhancement
from .surrogate import Surrogate
from .validate import validate

__version__ = "2.0.0"

__all__ = [
    "DEFAULT_MODES", "DETECTORS", "EmpiricalInterpolant", "FNOSurrogate", "FisherResult",
    "FrequencyDomainLikelihood", "NeuralSurrogate", "ParamSpace", "RandomFourierSurrogate",
    "RelativeBinningLikelihood", "STANDARD_HIGHER_MODES", "SVDBasis", "Surrogate", "Waveform",
    "WaveformSet", "aligo_psd_analytic", "aplus_psd", "ce_psd", "cutler_vallisneri_bias",
    "distinguishability_threshold", "eccsur_frequency_domain_source_model",
    "eccsur_time_domain_source_model", "et_d_psd", "evolve_ecc_peters", "fisher_analysis",
    "from_coorbital", "generate", "generate_set", "get_psd", "k_to_mode", "l2_error",
    "make_bilby_waveform_generator", "measure_at_frequency", "measure_eccentricity",
    "mismatch_psd", "mismatch_real_psd", "mismatch_white", "mode_to_k", "parse_modes",
    "peters_flux_enhancement", "propose_points", "refine_dataset", "sample_posterior", "spin_weighted_ylm",
    "synthesize_polarizations", "teob_available", "teob_dali", "time_grid", "to_coorbital",
    "torch_available", "toy_newtonian", "validate",
]
