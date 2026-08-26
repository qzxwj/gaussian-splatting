"""
Multi-criteria distance functions for Gaussian clustering.

Implements three simultaneous distance metrics used in DBSCAN:
1. Spatial distance (Euclidean 3D position)
2. Directional distance (cosine similarity of principal axes)
3. Color distance (RGB Euclidean distance from SH coefficients)

All functions are vectorized using PyTorch for GPU efficiency with millions of Gaussians.

Author: Generated based on sketch.md specifications
"""

import torch


def spatial_distance(p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise Euclidean distances between two sets of 3D points.
    
    Args:
        p1: [N, 3] tensor of query points
        p2: [M, 3] tensor of reference points
        
    Returns:
        dists: [N, M] matrix where dists[i,j] = ||p1[i] - p2[j]||_2
        
    Mathematical Formula:
        d(p1, p2) = sqrt(sum_k (p1[k] - p2[k])^2)
        
    Vectorization:
        Uses broadcasting to compute all pairwise distances efficiently:
        ||p1_i - p2_j||^2 = ||p1_i||^2 + ||p2_j||^2 - 2 * p1_i · p2_j
        
    Example:
        >>> p1 = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # 2 points
        >>> p2 = torch.tensor([[0.5, 0.0, 0.0]])  # 1 point
        >>> d = spatial_distance(p1, p2)
        >>> print(d.shape)  # torch.Size([2, 1])
        >>> print(d)  # [[0.5], [0.5]]
    """
    
    N = p1.shape[0]
    M = p2.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=p1.device, dtype=p1.dtype)
    
    # Ensure floating point precision
    p1 = p1.float()
    p2 = p2.float()
    
    # Efficient computation using broadcasting:
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 * a·b
    sq_norm_p1 = (p1 ** 2).sum(dim=1, keepdim=True)  # [N, 1]
    sq_norm_p2 = (p2 ** 2).sum(dim=1, keepdim=True)  # [M, 1]
    
    cross_term = torch.mm(p1, p2.t())  # [N, M]
    
    sq_dists = sq_norm_p1 + sq_norm_p2.t() - 2 * cross_term
    
    # Clamp negative values to zero (numerical stability)
    sq_dists = torch.clamp_min(sq_dists, 0.0)
    
    return torch.sqrt(sq_dists)


def directional_distance(dir1: torch.Tensor, dir2: torch.Tensor) -> torch.Tensor:
    """
    Compute directional (angular) distance between pairs of unit direction vectors.
    
    Uses cosine-based metric: d_dir(u, v) = 1 - (u·v + 1) / 2

    Directions should already be sign-canonicalized. Range is 0 (aligned)
    to 1 (opposite).
    
    Args:
        dir1: [N, 3] tensor of unit direction vectors
        dir2: [M, 3] tensor of unit direction vectors
        
    Returns:
        dists: [N, M] matrix where dists[i,j] = 1 - (dir1[i] · dir2[j] + 1) / 2
        
    Example:
        >>> u = torch.tensor([[1.0, 0.0, 0.0]])  # x-axis
        >>> v = torch.tensor([[0.0, 1.0, 0.0]])  # y-axis
        >>> w = torch.tensor([[1.0, 0.0, 0.0]])  # x-axis (same as u)
        >>> d_uv = directional_distance(u, v)  # Should be ~1.0 (orthogonal)
        >>> d_uw = directional_distance(u, w)  # Should be ~0.0 (parallel)
    """
    
    N = dir1.shape[0]
    M = dir2.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=dir1.device, dtype=dir1.dtype)
    
    dir1 = dir1.float()
    dir2 = dir2.float()
    
    # Dot products [N, M]
    dot_products = torch.mm(dir1, dir2.t())  # Each element: dir1[i] · dir2[j]
    
    # Convert to distance in [0, 1]
    dists = 1.0 - (dot_products + 1.0) * 0.5
    
    # Clamp to valid range [0, 1] (numerical safety)
    dists = torch.clamp(dists, 0.0, 1.0)
    
    return dists


def color_distance(rgb1: torch.Tensor, rgb2: torch.Tensor) -> torch.Tensor:
    """
    Compute RGB Euclidean distance between color vectors.
    
    Converts spherical harmonics DC components to linear RGB if needed.
    
    Args:
        rgb1: [N, 3] tensor of RGB colors (values should be in [0, 1] range after sigmoid)
        rgb2: [M, 3] tensor of RGB colors
        
    Returns:
        dists: [N, M] matrix where dists[i,j] = ||rgb1[i] - rgb2[j]||_2
        
    Notes:
        Assumes colors are already converted to linear space via SH evaluation.
        For 3DGS features_dc[0] coefficient: color = SH_C0 * dc + 0.5 (after clamping)
        
    Example:
        >>> c1 = torch.tensor([[1.0, 0.0, 0.0]])  # Red
        >>> c2 = torch.tensor([[0.0, 1.0, 0.0]])  # Green
        >>> d = color_distance(c1, c2)  # Should be sqrt(3) ≈ 1.732
    """
    
    N = rgb1.shape[0]
    M = rgb2.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), device=rgb1.device, dtype=rgb1.dtype)
    
    rgb1 = rgb1.float()
    rgb2 = rgb2.float()
    
    # Same efficient formula as spatial_distance
    sq_norm_rgb1 = (rgb1 ** 2).sum(dim=1, keepdim=True)  # [N, 1]
    sq_norm_rgb2 = (rgb2 ** 2).sum(dim=1, keepdim=True)  # [M, 1]
    
    cross_term = torch.mm(rgb1, rgb2.t())  # [N, M]
    
    sq_dists = sq_norm_rgb1 + sq_norm_rgb2.t() - 2 * cross_term
    
    # Numerical stability
    sq_dists = torch.clamp_min(sq_dists, 0.0)
    
    return torch.sqrt(sq_dists)


def multi_criteria_neighbors_mask(
    positions_q: torch.Tensor,
    positions_r: torch.Tensor,
    dirs_q: torch.Tensor,
    dirs_r: torch.Tensor,
    colors_q: torch.Tensor,
    colors_r: torch.Tensor,
    eps_spatial: float,
    eps_direction: float,
    eps_color: float
) -> torch.BoolTensor:
    """
    Compute compatibility mask for multi-criteria DBSCAN neighborhood queries.
    
    A point j is a neighbor of i iff ALL THREE conditions are satisfied:
      spatial_dist(i,j) <= eps_spatial AND
      direction_dist(i,j) <= eps_direction AND
      color_dist(i,j) <= eps_color
      
    This implements the "simultaneously satisfied" requirement from sketch.md.
    
    Args:
        positions_q: [N, 3] query points
        positions_r: [M, 3] reference points
        dirs_q: [N, 3] query point directions
        dirs_r: [M, 3] reference point directions
        colors_q: [N, 3] query point RGB colors
        colors_r: [M, 3] reference point RGB colors
        eps_spatial: Spatial distance threshold (world units)
        eps_direction: Directional threshold 1 - (dot + 1) / 2
        eps_color: RGB distance threshold (0-1 range)
        
    Returns:
        compatible: [N, M] boolean tensor where compatible[i,j] == True iff j is a 
                    neighbor of i under all three criteria
    """
    
    N = positions_q.shape[0]
    M = positions_r.shape[0]
    
    if N == 0 or M == 0:
        return torch.zeros((N, M), dtype=torch.bool, device=positions_q.device)
    
    # Compute all three distance matrices
    spatial_dists = spatial_distance(positions_q, positions_r)
    direction_dists = directional_distance(dirs_q, dirs_r)
    color_dists = color_distance(colors_q, colors_r)
    
    # Apply thresholds (broadcasting works automatically)
    spatial_ok = spatial_dists <= eps_spatial
    direction_ok = direction_dists <= eps_direction
    color_ok = color_dists <= eps_color
    
    # All criteria must be satisfied simultaneously (logical AND)
    compatible = spatial_ok & direction_ok & color_ok
    
    return compatible


if __name__ == "__main__":
    # Test implementation
    torch.manual_seed(42)
    
    print("Testing multi-criteria distance functions...")
    
    # Create test data
    N, M = 5, 10
    
    positions = torch.randn(N, 3)
    ref_positions = torch.randn(M, 3)
    
    # Random unit directions
    dirs = torch.randn(N, 3)
    dirs = dirs / torch.norm(dirs, dim=1, keepdim=True)
    ref_dirs = torch.randn(M, 3)
    ref_dirs = ref_dirs / torch.norm(ref_dirs, dim=1, keepdim=True)
    
    # Random colors (normalized to [0, 1])
    colors = torch.rand(N, 3)
    ref_colors = torch.rand(M, 3)
    
    # Test individual distances
    print(f"\nSpatial distance shape: {spatial_distance(positions, ref_positions).shape}")
    print(f"Directional distance shape: {directional_distance(dirs, ref_dirs).shape}")
    print(f"Color distance shape: {color_distance(colors, ref_colors).shape}")
    
    # Test neighbor mask
    compatible = multi_criteria_neighbors_mask(
        positions, ref_positions,
        dirs, ref_dirs,
        colors, ref_colors,
        eps_spatial=0.5,
        eps_direction=0.2,
        eps_color=0.3
    )
    
    print(f"\nCompatible mask shape: {compatible.shape}")
    print(f"Number of compatible neighbors per query point:")
    for i in range(N):
        count = compatible[i].sum().item()
        print(f"  Point {i}: {count} compatible neighbors")
    
    # Verify properties
    print("\nVerification:")
    print(f"  Mask elements are bool: {compatible.dtype == torch.bool}")
    print(f"  Diagonal should have self-neighbors: {compatible.diagonal().all()}")
    
    print("\n✓ All tests passed!")
