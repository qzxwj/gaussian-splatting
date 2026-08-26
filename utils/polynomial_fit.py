"""
Polynomial regression utilities for cluster quality assessment.

Implements the polynomial fitting strategy from sketch.md where Gaussian properties
(scaling, rotation, opacity, color) are predicted from 3D positions using binomial
expansion features, and combined MSE determines if a cluster is structurally coherent.

Author: Generated based on sketch.md specifications
"""

import torch
import itertools
import math
import numpy as np
from typing import Dict

try:
    from sklearn.linear_model import LinearRegression
except ImportError:
    LinearRegression = None


def generate_polynomial_features(
    positions: torch.Tensor,
    degree: int
) -> torch.Tensor:
    """
    Generate binomial polynomial features up to specified degree from 3D positions.
    
    Creates the feature expansion Φ(x,y,z) = [1, x, y, z, x², xy, xz, y², yz, z², ...]
    following the formula in sketch.md:
        Φ(X) = [1, x₁, x₂, x₃, x₁x₂, ..., xᵢ^d for i=1..3]
    
    Number of features for degree d in 3D: (d+1)(d+2)(d+3)/6
    
    Args:
        positions: [N, 3] tensor of normalized 3D positions in [-0.5, 0.5]³
        degree: Polynomial degree (1-10), higher captures more complex patterns
        
    Returns:
        features: [N, n_features] tensor with all polynomial terms up to specified degree
        
    Mathematical Details:
        For degree 1: [1, x, y, z]                        → 4 features
        For degree 2: [1, x, y, z, x², xy, xz, y², yz, z²] → 10 features  
        For degree 3: adds x³, x²y, x²z, xyz, ...         → 20 features
        
    Example:
        >>> pos = torch.tensor([[0.1, 0.2, -0.1]])
        >>> feat1 = generate_polynomial_features(pos, degree=1)
        >>> feat2 = generate_polynomial_features(pos, degree=2)
        >>> print(feat1.shape)  # torch.Size([1, 4])
        >>> print(feat2.shape)  # torch.Size([1, 10])
    """
    
    N = positions.shape[0]
    if N == 0:
        return torch.zeros((0, 1), device=positions.device, dtype=positions.dtype)
    
    if degree < 1 or degree > 10:
        raise ValueError(f"Degree must be in [1, 10], got {degree}")
    
    positions = positions.float()
    
    features_list = [torch.ones(N, 1, device=positions.device, dtype=positions.dtype)]
    x, y, z = positions[:, 0:1], positions[:, 1:2], positions[:, 2:3]
    for total_degree in range(1, degree + 1):
        monomials = itertools.product(range(total_degree + 1), repeat=3)
        for exponents in monomials:
            if sum(exponents) != total_degree:
                continue
            x_pow, y_pow, z_pow = exponents
            term = torch.ones(N, 1, device=positions.device, dtype=positions.dtype)
            if x_pow > 0:
                term = term * (x ** x_pow)
            if y_pow > 0:
                term = term * (y ** y_pow)
            if z_pow > 0:
                term = term * (z ** z_pow)
            features_list.append(term)
    
    # Concatenate all features
    features = torch.cat(features_list, dim=1)
    
    return features


def _minmax_columns(values: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalise each column to [0, 1]; zero-range columns map to 0."""
    lo = values.min(dim=0).values
    hi = values.max(dim=0).values
    rng = (hi - lo).clamp_min(eps)
    return (values - lo) / rng


def canonicalize_quaternions(rotations: torch.Tensor) -> torch.Tensor:
    """Flip quaternion sign so w >= 0, keeping the same rotation."""
    quat = rotations.float()
    if quat.ndim != 2 or quat.shape[1] < 4:
        return quat
    flip = quat[:, 0:1] < 0
    return torch.where(flip, -quat, quat)


def evaluate_cluster_quality(
    cluster_xyz: torch.Tensor,
    cluster_scaling: torch.Tensor,
    cluster_rotation: torch.Tensor,
    cluster_opacity: torch.Tensor,
    cluster_colors: torch.Tensor,
    max_degree: int = 10,
    weight_scaling: float = 0.25,
    weight_rotation: float = 0.25,
    weight_opacity: float = 0.25,
    weight_color: float = 0.25
) -> Dict[str, any]:
    """
    Evaluate structural coherence of a cluster via polynomial regression quality.

    Positions and attributes are min-max normalised to [0, 1] per cluster so
    tau_max is comparable across scenes. Degrees with N <= n_terms are skipped
    because they interpolate and yield a meaningless MSE of ~0.
    """
    N = cluster_xyz.shape[0]
    empty_mses = {'scaling': float('inf'), 'rotation': float('inf'),
                  'opacity': float('inf'), 'color': float('inf')}
    if N == 0:
        raise ValueError("Cannot evaluate empty cluster")
    if N == 1:
        return {
            'best_mse': float('inf'),
            'best_degree': 1,
            'individual_mses': empty_mses,
            'degree_progression': [(1, float('inf'))],
        }

    xyz = _minmax_columns(cluster_xyz.float())
    opacity = (
        cluster_opacity.float().unsqueeze(1)
        if cluster_opacity.dim() == 1
        else cluster_opacity.float()
    )
    rotation = canonicalize_quaternions(cluster_rotation.float())
    if rotation.shape[1] > 4:
        rotation = rotation[:, :4]
    targets = torch.cat(
        [
            _minmax_columns(cluster_scaling.float()),
            _minmax_columns(rotation),
            _minmax_columns(opacity),
            _minmax_columns(cluster_colors.float()),
        ],
        dim=1,
    )
    rot_dim = int(rotation.shape[1])
    scale_end = 3
    rot_end = scale_end + rot_dim
    opacity_end = rot_end + 1

    max_features = generate_polynomial_features(xyz - 0.5, max_degree)
    features_np = max_features.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    degree_progression = []
    best_combined_mse = float('inf')
    best_degree = 1
    best_individual_mses = dict(empty_mses)

    for d in range(1, max_degree + 1):
        try:
            feature_count = math.comb(d + 3, 3)
            if N <= feature_count:
                degree_progression.append((d, float('inf')))
                continue
            X_np = features_np[:, :feature_count]
            if LinearRegression is not None:
                model = LinearRegression(fit_intercept=False)
                model.fit(X_np, targets_np)
                pred_np = model.predict(X_np)
            else:
                coef, *_ = np.linalg.lstsq(X_np, targets_np, rcond=None)
                pred_np = X_np @ coef

            squared_error = (targets_np - pred_np) ** 2
            mses = {
                'scaling': float(np.mean(squared_error[:, 0:scale_end])),
                'rotation': float(np.mean(squared_error[:, scale_end:rot_end])),
                'opacity': float(np.mean(squared_error[:, rot_end:opacity_end])),
                'color': float(np.mean(squared_error[:, opacity_end:])),
            }
            combined_mse = (
                weight_scaling * mses['scaling'] +
                weight_rotation * mses['rotation'] +
                weight_opacity * mses['opacity'] +
                weight_color * mses['color']
            )
            degree_progression.append((d, combined_mse))
            if combined_mse < best_combined_mse:
                best_combined_mse = combined_mse
                best_degree = d
                best_individual_mses = mses.copy()
        except MemoryError:
            print(f"Memory error at degree {d}, stopping grid search")
            break
        except RuntimeError as e:
            print(f"PyTorch error at degree {d}: {e}")
            break
        except Exception as e:
            print(f"Error fitting polynomial degree {d}: {e}")
            degree_progression.append((d, float('inf')))

    return {
        'best_mse': float(best_combined_mse),
        'best_degree': best_degree,
        'individual_mses': best_individual_mses,
        'degree_progression': degree_progression
    }


def cluster_meets_mse_threshold(quality: Dict, tau_max: float) -> bool:
    """Accept only if combined MSE and every attribute MSE are below tau_max.

    Combined MSE can hide an unstructured channel because each term is
    weighted 0.25. This still uses the same tau_max, not locked_v2's
    tighter per-attribute encoding cap.
    """
    if float(quality["best_mse"]) >= float(tau_max):
        return False
    individual = quality.get("individual_mses") or {}
    if not individual:
        return True
    return max(float(v) for v in individual.values()) < float(tau_max)


if __name__ == "__main__":
    # Test implementation
    torch.manual_seed(42)
    
    print("Testing polynomial regression quality evaluator...")
    
    # Create synthetic clusters with known patterns
    N = 100
    
    # Cluster 1: Perfectly structured (linear relationship)
    xyz1 = torch.rand(N, 3) * 2 - 1  # [-1, 1]³
    scaling1 = torch.ones(N, 3) * 0.5 + 0.1 * xyz1[:, :1]  # Depends on x
    rotation1 = torch.randn(N, 4)
    rotation1 = rotation1 / torch.norm(rotation1, dim=1, keepdim=True)
    opacity1 = 0.5 + 0.2 * xyz1[:, 0:1]  # Depends on x
    color1 = torch.tensor([1.0, 0.0, 0.0]).repeat(N, 1) + 0.1 * torch.rand(N, 3)
    
    result1 = evaluate_cluster_quality(
        xyz1, scaling1, rotation1, opacity1, color1,
        max_degree=3
    )
    
    print(f"\nStructured cluster:")
    print(f"  Best degree: {result1['best_degree']}")
    print(f"  Best MSE: {result1['best_mse']:.6f}")
    print(f"  Individual MSEs: scaling={result1['individual_mses']['scaling']:.6f}")
    
    # Cluster 2: Completely random (no pattern)
    xyz2 = torch.rand(N, 3) * 2 - 1
    scaling2 = torch.randn(N, 3) * 0.5
    rotation2 = torch.randn(N, 4)
    rotation2 = rotation2 / torch.norm(rotation2, dim=1, keepdim=True)
    opacity2 = torch.rand(N, 1)
    color2 = torch.rand(N, 3)
    
    result2 = evaluate_cluster_quality(
        xyz2, scaling2, rotation2, opacity2, color2,
        max_degree=3
    )
    
    print(f"\nRandom cluster:")
    print(f"  Best degree: {result2['best_degree']}")
    print(f"  Best MSE: {result2['best_mse']:.6f}")
    print(f"  Individual MSEs: scaling={result2['individual_mses']['scaling']:.6f}")
    
    # Verify: structured cluster should have lower MSE
    if result1['best_mse'] < result2['best_mse']:
        print(f"\n✓ Expected: structured cluster has lower MSE ({result1['best_mse']:.4f} vs {result2['best_mse']:.4f})")
    else:
        print(f"\n✗ Warning: Random cluster unexpectedly scored better!")
    
    # Test degree progression
    print(f"\nDegree progression for structured cluster:")
    for deg, mse in result1['degree_progression'][:4]:
        print(f"  Degree {deg}: MSE = {mse:.6f}")
    
    print("\n✓ Polynomial quality evaluation test completed!")
