"""eccsur: fast surrogates for eccentric binary-black-hole waveforms (TEOBResumS-Dalí, SEOBNRv5EHM)."""

from .adaptive import propose_points, refine_dataset
from .bilby_plugin import (
    eccsur_frequency_domain_source_model,
    eccsur_precessing_frequency_domain_source_model,
    eccsur_precessing_time_domain_source_model,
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
from .hybrid import e_at_tref_from_fref, estimate_f22_at_time, hybridize_early_inspiral
from .jax_backend import DifferentiableSurrogate, jax_available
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
    PREC_9D_NAMES,
    PREC_NAMES,
    PrecessingSet,
    PrecessingSurrogate,
    canonicalize,
    coprecessing_to_inertial,
    generate_precessing_set,
    inertial_to_coprecessing,
    precessing_space,
    precessing_space_9d,
    teob_precessing_inertial,
    validate_precessing,
)
from .neural import FNOSurrogate, NeuralSurrogate, RandomFourierSurrogate, torch_available
from .reduced_basis import EmpiricalInterpolant, SVDBasis
from .sampling import ParamSpace, peters_flux_enhancement
from .models import ChecksumError, ModelCard, download_model, list_models, load_model, model_info
from .pycbc_plugin import (
    generate_pycbc_fd_arrays,
    generate_pycbc_td_arrays,
    pycbc_fd_seobnr,
    pycbc_fd_teob,
    pycbc_fd_teob_e040,
    pycbc_td_seobnr,
    pycbc_td_teob,
    pycbc_td_teob_e040,
)
from .surrogate import CheckpointError, Surrogate
from .uq import HybridSurrogateEvaluator, SurrogateUncertainty, UncertaintyEstimate
from .validate import validate

__version__ = "3.2.0"

__all__ = [
    "CheckpointError", "ChecksumError", "DEFAULT_MODES", "DETECTORS", "DifferentiableSurrogate",
    "EmpiricalInterpolant", "FNOSurrogate", "FisherResult", "FrequencyDomainLikelihood",
    "HybridSurrogateEvaluator", "ModelCard", "NeuralSurrogate", "PREC_9D_NAMES", "PREC_NAMES",
    "ParamSpace", "PrecessingSet", "PrecessingSurrogate", "RandomFourierSurrogate", "RelativeBinningLikelihood",
    "STANDARD_HIGHER_MODES", "SVDBasis", "Surrogate", "SurrogateUncertainty",
    "UncertaintyEstimate", "Waveform", "WaveformSet", "aligo_psd_analytic", "aplus_psd",
    "canonicalize", "ce_psd", "coprecessing_to_inertial", "cutler_vallisneri_bias",
    "distinguishability_threshold", "download_model", "e_at_tref_from_fref",
    "eccsur_frequency_domain_source_model", "eccsur_precessing_frequency_domain_source_model",
    "eccsur_precessing_time_domain_source_model", "eccsur_time_domain_source_model",
    "estimate_f22_at_time", "et_d_psd", "evolve_ecc_peters", "fisher_analysis", "from_coorbital",
    "generate", "generate_precessing_set", "generate_pycbc_fd_arrays", "generate_pycbc_td_arrays",
    "generate_set", "get_psd", "hybridize_early_inspiral", "inertial_to_coprecessing",
    "jax_available", "k_to_mode", "l2_error", "list_models", "load_model",
    "make_bilby_waveform_generator", "measure_at_frequency", "measure_eccentricity",
    "mismatch_psd", "mismatch_real_psd", "mismatch_white", "mode_to_k", "model_info",
    "parse_modes", "peters_flux_enhancement", "precessing_space", "precessing_space_9d",
    "propose_points", "pycbc_fd_seobnr",
    "pycbc_fd_teob", "pycbc_fd_teob_e040", "pycbc_td_seobnr", "pycbc_td_teob",
    "pycbc_td_teob_e040", "refine_dataset", "sample_posterior", "seobnr_available",
    "seobnrv5ehm", "spin_weighted_ylm", "standardize_modes", "synthesize_polarizations",
    "teob_available", "teob_dali", "teob_precessing_inertial", "time_grid", "to_coorbital",
    "torch_available", "toy_newtonian", "validate", "validate_precessing",
]
