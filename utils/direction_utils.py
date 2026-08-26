"""
Direction extraction utilities for Gaussian clustering.

Extracts principal directions from Gaussian covariance matrices using eigenvalue decomposition.
These directions are used in multi-criteria DBSCAN clustering to ensure spatially close 
Gaussians also share similar orientation.

Author: Generated based on sketch.md specifications
"""

import torch
from typing import Tuple


def canonicalize_directions(directions: torch.Tensor) -> torch.Tensor:
    """Flip each unit direction so its dominant coordinate is non-negative."""
    if directions.numel() == 0:
        return directions
    dirs = torch.nn.functional.normalize(directions.float(), p=2, dim=1)
    dominant = dirs.abs().argmax(dim=1, keepdim=True)
    sign = torch.gather(dirs, 1, dominant)
    sign = torch.where(sign == 0, torch.ones_like(sign), sign.sign())
    return torch.nn.functional.normalize(dirs * sign, p=2, dim=1)


def extract_principal_directions(
    scalings: torch.Tensor,
    rotations: torch.Tensor,
    activated: bool = False,
) -> torch.Tensor:
    """
    Extract principal (largest axis) directions from Gaussian scale/rotation parameters.
    
    For each Gaussian, computes the 3x3 covariance matrix from scale and rotation,
    then performs eigenvalue decomposition to find the principal axis (direction of
    maximum variance).
    
    Args:
        scalings: [N, 3] log-scale axis lengths, or activated axis lengths if
            ``activated`` is True
        rotations: [N, 4] tensor of unit quaternions (w, x, y, z)
        activated: If True, ``scalings`` are already exp(s) axis lengths
        
    Returns:
        directions: [N, 3] tensor of unit vectors representing principal axes
                   Each row is a normalized eigenvector corresponding to largest eigenvalue
    
    Mathematical Details:
        1. Compute scaling matrix S = diag(exp(scale_x), exp(scale_y), exp(scale_z))
        2. Convert quaternion q=(w,x,y,z) to rotation matrix R
        3. Covariance Σ = R @ S @ S @ R.T
        4. Eigenvalue decomposition: Σ v_i = λ_i v_i
        5. Return eigenvector v_max corresponding to largest λ
        
    Example:
        >>> scalings = torch.tensor([[1.0, 1.0, 1.0]])  # isotropic
        >>> rotations = torch.tensor([1.0, 0.0, 0.0, 0.0])  # identity quaternion
        >>> directions = extract_principal_directions(scalings, rotations)
        >>> print(directions.shape)  # torch.Size([1, 3])
    """
    
    N = scalings.shape[0]
    if N == 0:
        return torch.zeros((0, 3), device=scalings.device, dtype=scalings.dtype)
    
    # Ensure inputs are floating point
    scalings = scalings.float()
    rotations = rotations.float()
    
    axes = scalings if activated else torch.exp(scalings)
    
    # Step 2: Build diagonal scaling matrix elements
    sx, sy, sz = axes[:, 0], axes[:, 1], axes[:, 2]
    
    # Step 3: Extract quaternion components (w, x, y, z)
    w, qx, qy, qz = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    
    # Step 4: Compute rotation matrix elements directly
    # R = [r00 r01 r02; r10 r11 r12; r20 r21 r22]
    # where R is built from quaternion as per standard formula
    two_x = 2 * qx
    two_y = 2 * qy
    two_z = 2 * qz
    two_w = 2 * w
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = w * qx
    wy = w * qy
    wz = w * qz
    
    # Rotation matrix elements
    R = torch.zeros((N, 3, 3), device=rotations.device, dtype=rotations.dtype)
    R[:, 0, 0] = 1 - 2 * (yy + zz)
    R[:, 0, 1] = 2 * (xy - wz)
    R[:, 0, 2] = 2 * (xz + wy)
    R[:, 1, 0] = 2 * (xy + wz)
    R[:, 1, 1] = 1 - 2 * (xx + zz)
    R[:, 1, 2] = 2 * (yz - wx)
    R[:, 2, 0] = 2 * (xz - wy)
    R[:, 2, 1] = 2 * (yz + wx)
    R[:, 2, 2] = 1 - 2 * (xx + yy)
    
    # Step 5: Compute covariance Σ = R @ diag(sx², sy², sz²) @ R.T
    sx2, sy2, sz2 = sx**2, sy**2, sz**2
    
    # Manual matrix multiplication for efficiency
    sigma_00 = R[:, 0, 0]**2 * sx2 + R[:, 0, 1]**2 * sy2 + R[:, 0, 2]**2 * sz2
    sigma_01 = R[:, 0, 0]*R[:, 1, 0]*sx2 + R[:, 0, 1]*R[:, 1, 1]*sy2 + R[:, 0, 2]*R[:, 1, 2]*sz2
    sigma_02 = R[:, 0, 0]*R[:, 2, 0]*sx2 + R[:, 0, 1]*R[:, 2, 1]*sy2 + R[:, 0, 2]*R[:, 2, 2]*sz2
    
    sigma_11 = R[:, 1, 0]**2 * sx2 + R[:, 1, 1]**2 * sy2 + R[:, 1, 2]**2 * sz2
    sigma_12 = R[:, 1, 0]*R[:, 2, 0]*sx2 + R[:, 1, 1]*R[:, 2, 1]*sy2 + R[:, 1, 2]*R[:, 2, 2]*sz2
    
    sigma_22 = R[:, 2, 0]**2 * sx2 + R[:, 2, 1]**2 * sy2 + R[:, 2, 2]**2 * sz2
    
    # Stack into symmetric 3x3 tensors
    sigma = torch.stack([
        torch.stack([sigma_00, sigma_01, sigma_02], dim=1),
        torch.stack([sigma_01, sigma_11, sigma_12], dim=1),
        torch.stack([sigma_02, sigma_12, sigma_22], dim=1)
    ], dim=0).permute(1, 2, 0)  # [N, 3, 3]
    
    # Step 6: Eigenvalue decomposition for each 3x3 matrix
    # Use torch.linalg.eigh for symmetric matrices (more stable)
    try:
        eigenvalues, eigenvectors = torch.linalg.eigh(sigma)
        # eigenvalues: [N, 3], eigenvectors: [N, 3, 3]
        # Columns of eigenvectors correspond to eigenvalues in increasing order
        principal_dirs = eigenvectors[:, :, 2]
    except RuntimeError as e:
        # Fallback for numerical instability
        print(f"Eigenvalue decomposition failed: {e}")
        print("Using fallback heuristic: assume identity rotation")
        principal_dirs = torch.zeros_like(sigma[:, 0, :])
        principal_dirs[:, 0] = 1.0  # Default to x-axis
        
    # Normalize to ensure unit vectors (numerical precision)
    principal_dirs = torch.nn.functional.normalize(principal_dirs, p=2, dim=1)
    
    return principal_dirs


def compute_covariance_matrices(scalings: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    """
    Helper function: Compute full 3x3 covariance matrices for all Gaussians.
    
    This can be useful for debugging or alternative clustering strategies that
    use full covariance instead of just principal direction.
    
    Args:
        scalings: [N, 3] log-scale parameters
        rotations: [N, 4] quaternion parameters (w, x, y, z)
        
    Returns:
        covariances: [N, 3, 3] symmetric positive-definite covariance matrices
    """
    N = scalings.shape[0]
    if N == 0:
        return torch.zeros((0, 3, 3), device=scalings.device, dtype=scalings.dtype)
    
    scalings = scalings.float()
    rotations = rotations.float()
    
    # Exponentiate scales
    axes = torch.exp(scalings)
    sx, sy, sz = axes[:, 0], axes[:, 1], axes[:, 2]
    
    # Quaternion to rotation matrix
    w, qx, qy, qz = rotations[:, 0], rotations[:, 1], rotations[:, 2], rotations[:, 3]
    
    two_x, two_y, two_z, two_w = 2 * qx, 2 * qy, 2 * qz, 2 * w
    xx, yy, zz = qx**2, qy**2, qz**2
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = w*qx, w*qy, w*qz
    
    # Rotation matrix
    R = torch.zeros((N, 3, 3), device=rotations.device)
    R[:, 0, 0] = 1 - 2 * (yy + zz)
    R[:, 0, 1] = 2 * (xy - wz)
    R[:, 0, 2] = 2 * (xz + wy)
    R[:, 1, 0] = 2 * (xy + wz)
    R[:, 1, 1] = 1 - 2 * (xx + zz)
    R[:, 1, 2] = 2 * (yz - wx)
    R[:, 2, 0] = 2 * (xz - wy)
    R[:, 2, 1] = 2 * (yz + wx)
    R[:, 2, 2] = 1 - 2 * (xx + yy)
    
    # Scaling squared
    sx2, sy2, sz2 = sx**2, sy**2, sz**2
    
    # Full covariance computation
    sigma = torch.zeros((N, 3, 3), device=scalings.device)
    for i in range(3):
        for j in range(3):
            term = 0.0
            for k in range(3):
                if k == 0:
                    s_k = sx2
                elif k == 1:
                    s_k = sy2
                else:
                    s_k = sz2
                term += R[:, i, k] * R[:, j, k] * s_k
            sigma[:, i, j] = term
            
    return sigma


if __name__ == "__main__":
    # Test the implementation
    torch.manual_seed(42)
    N = 100
    
    # Generate random Gaussians
    scalings = torch.randn(N, 3) * 0.1 + 1.0  # Around 1.0
    rotations = torch.randn(N, 4)
    rotations = rotations / torch.norm(rotations, dim=1, keepdim=True)  # Normalize
    
    print(f"Input shapes: scalings={scalings.shape}, rotations={rotations.shape}")
    
    directions = extract_principal_directions(scalings, rotations)
    print(f"Output shape: directions={directions.shape}")
    print(f"Sample directions:\n{directions[:5]}")
    
    # Verify unit length
    norms = torch.norm(directions, dim=1)
    print(f"Direction norms (should be ~1.0): min={norms.min():.6f}, max={norms.max():.6f}")
    
    # Test with isotropic Gaussians
    isotropic_scales = torch.ones(5, 3) * 0.5
    identity_quats = torch.ones(5, 4)
    identity_quats[:, 0] = 1.0  # w=1, x=y=z=0 is identity
    
    iso_dirs = extract_principal_directions(isotropic_scales, identity_quats)
    print(f"\nIsotropic Gaussian directions (should be random but consistent):\n{iso_dirs}")
