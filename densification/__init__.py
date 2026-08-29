"""Multi-cue, cluster-budgeted Gaussian densification."""

from .multi_cue_budgeted_densification import (
    DensificationDecision,
    MultiCueBudgetConfig,
    build_densification_decision,
    densification_gradients,
    has_active_spatial_groups,
)
from .multiview_error import compute_multiview_error_score
from .spatio_spectral_importance import (
    SpatioSpectralConfig,
    SpatioSpectralImportance,
)

__all__ = [
    "DensificationDecision",
    "MultiCueBudgetConfig",
    "SpatioSpectralConfig",
    "SpatioSpectralImportance",
    "build_densification_decision",
    "compute_multiview_error_score",
    "densification_gradients",
    "has_active_spatial_groups",
]
