"""eccsur: fast surrogates for eccentric binary-black-hole waveforms (TEOBResumS-Dalí, SEOBNRv5EHM)."""

from .adaptive import propose_points, refine_dataset
from .bilby_plugin import (
    eccsur_frequency_domain_source_model,
    eccsur_time_domain_source_model,
    make_bilby_waveform_generator,
)
from .dataset import WaveformSet, generate_set, time_grid
from .eccentricity import evolve_ecc_peters, measure as measure_eccentricity, measure_at_frequency
from .generators import (
    Waveform,
    generate,
    seobnr_available,
    seobnrv5ehm,
    standardize_modes,
    teob_available,
    teob_dali,
    toy_newtonian,
)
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
from .precession import (
    PrecessingSet,
    PrecessingSurrogate,
    canonicalize,
    coprecessing_to_inertial,
    generate_precessing_set,
    inertial_to_coprecessing,
    teob_precessing_inertial,
    validate_precessing,
)
from .neural import FNOSurrogate, NeuralSurrogate, RandomFourierSurrogate, torch_available
from .reduced_basis import EmpiricalInterpolant, SVDBasis
from .sampling import ParamSpace, peters_flux_enhancement
from .models import ChecksumError, ModelCard, download_model, list_models, load_model, model_info
from .surrogate import CheckpointError, Surrogate
from .validate import validate

__version__ = "3.1.0"

__all__ = [
    "CheckpointError", "ChecksumError", "DEFAULT_MODES", "DETECTORS", "ModelCard",
    "download_model", "list_models", "load_model", "model_info", "EmpiricalInterpolant", "FNOSurrogate", "FisherResult",
    "FrequencyDomainLikelihood", "NeuralSurrogate", "ParamSpace", "PrecessingSet", "PrecessingSurrogate",
    "RandomFourierSurrogate",
    "RelativeBinningLikelihood", "STANDARD_HIGHER_MODES", "SVDBasis", "Surrogate", "Waveform",
    "WaveformSet", "aligo_psd_analytic", "aplus_psd", "ce_psd", "cutler_vallisneri_bias",
    "canonicalize", "coprecessing_to_inertial", "distinguishability_threshold",
    "eccsur_frequency_domain_source_model",
    "eccsur_time_domain_source_model", "et_d_psd", "evolve_ecc_peters", "fisher_analysis",
    "from_coorbital", "generate", "generate_precessing_set", "generate_set", "get_psd",
    "inertial_to_coprecessing", "k_to_mode", "l2_error",
    "make_bilby_waveform_generator", "measure_at_frequency", "measure_eccentricity",
    "mismatch_psd", "mismatch_real_psd", "mismatch_white", "mode_to_k", "parse_modes",
    "peters_flux_enhancement", "propose_points", "refine_dataset", "sample_posterior",
    "seobnr_available", "seobnrv5ehm", "spin_weighted_ylm", "standardize_modes",
    "synthesize_polarizations", "teob_available", "teob_dali", "teob_precessing_inertial", "time_grid",
    "to_coorbital",
    "torch_available", "toy_newtonian", "validate", "validate_precessing",
]
