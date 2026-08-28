"""
Multi-criteria DBSCAN clustering implementation for Gaussian partitioning.

Implements the specialized DBSCAN variant from sketch.md that considers three 
simultaneous criteria: spatial proximity, directional similarity, and color coherence.

Uses k-d tree for efficient spatial neighbor search (O(N log N) instead of O(N²)).

Author: Generated based on sketch.md specifications
"""

import torch
import numpy as np
from typing import Tuple, List

try:
    from sklearn.neighbors import KDTree
except ImportError:
    KDTree = None

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
except ImportError:
    coo_matrix = None
    connected_components = None


def resolve_eps_spatial(
    xyz: torch.Tensor,
    knn: int = 4,
    multiplier: float = 4.0,
    fallback: float = 0.0,
) -> float:
    """Return 4 * median kNN distance, falling back to a positive radius."""
    n = int(xyz.shape[0])
    if n <= 1:
        return max(float(fallback), 1e-8)
    xyz_np = xyz.detach().cpu().numpy().astype(np.float64, copy=False)
    k_query = min(int(knn) + 1, n)
    if KDTree is not None:
        tree = KDTree(xyz_np, metric="euclidean")
        dist, _ = tree.query(xyz_np, k=k_query)
        dist = np.atleast_2d(dist)
        col = min(int(knn), dist.shape[1] - 1)
        median = float(np.median(dist[:, col]))
    else:
        sq = ((xyz_np[:, None, :] - xyz_np[None, :, :]) ** 2).sum(axis=2)
        np.fill_diagonal(sq, np.inf)
        kth = min(int(knn), n - 1)
        knn_dist = np.sqrt(np.partition(sq, kth, axis=1)[:, kth])
        median = float(np.median(knn_dist))
    resolved = median * float(multiplier)
    if not np.isfinite(resolved) or resolved <= 0:
        return max(float(fallback), 1e-8)
    return resolved


def multi_criteria_dbscan(
    xyz: torch.Tensor,
    colors: torch.Tensor,
    directions: torch.Tensor,
    eps_spatial: float,
    eps_direction: float,
    eps_color: float,
    min_samples: int = 5,
    log_scales: torch.Tensor = None,
    eps_log_scale: float = float("inf"),
    eps_anisotropy: float = float("inf"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Perform multi-criteria DBSCAN clustering on Gaussians.
    
    Finds clusters of structurally coherent Gaussians where each member satisfies:
      - Spatial proximity (within eps_spatial in 3D)
      - Directional similarity (cosine diff <= eps_direction)  
      - Color coherence (RGB difference <= eps_color)
    
    Args:
        xyz: [N, 3] tensor of Gaussian positions (world coordinates)
        colors: [N, 3] tensor of linear RGB colors (after SH evaluation)
        directions: [N, 3] tensor of principal axis unit vectors
        eps_spatial: Spatial neighborhood radius (world units)
        eps_direction: Maximum directional distance 1 - (dot + 1) / 2
        eps_color: Maximum color Euclidean distance
        min_samples: Minimum neighbors for core point classification
        
    Returns:
        cluster_ids: [N] int32 tensor where:
            - Positive integers (0, 1, 2, ...) denote cluster membership
            - -1 denotes noise points (no cluster)
        is_core: [N] boolean tensor indicating which points are core points
    
    Algorithm Complexity:
        - k-d tree build: O(N log N)
        - Neighbor queries: O(N log N + N * avg_neighbors)
        - BFS clustering: O(N + E) where E is number of edges
        
        Total: O(N log N) for well-clustered data
    
    Example:
        >>> xyz = torch.tensor([[0,0,0], [0.01,0,0], [10,0,0], [10.01,0,0]])  # 2 clusters
        >>> colors = torch.tensor([[1,0,0], [1,0,0], [0,1,0], [0,1,0]])  # Red/Green
        >>> dirs = torch.ones_like(xyz) * torch.tensor([1,0,0])  # All x-axis
        >>> labels, cores = multi_criteria_dbscan(xyz, colors, dirs, 0.1, 0.0, 0.1)
        >>> print(labels)  # [0, 0, 1, 1] or similar (two clusters detected)
    """
    
    N = xyz.shape[0]
    if N == 0:
        return torch.zeros((0,), dtype=torch.int32, device=xyz.device), \
               torch.zeros((0,), dtype=torch.bool, device=xyz.device)
    
    if N == 1:
        # Single point cannot form cluster (needs min_samples >= 2)
        return torch.tensor([-1], dtype=torch.int32, device=xyz.device), \
               torch.tensor([False], dtype=torch.bool, device=xyz.device)
    
    # Convert to numpy for sklearn k-d tree (more efficient than custom CUDA)
    xyz_np = xyz.cpu().numpy()
    directions_np = directions.cpu().numpy()
    colors_np = colors.cpu().numpy()
    log_scales_np = None if log_scales is None else log_scales.detach().cpu().numpy()
    
    if KDTree is None or coo_matrix is None or connected_components is None:
        if N > 10_000:
            raise RuntimeError(
                "scikit-learn and scipy are required for grouping more than 10,000 Gaussians"
            )
        sq_dist = ((xyz_np[:, None, :] - xyz_np[None, :, :]) ** 2).sum(axis=2)
        candidate_rows, candidate_cols = np.nonzero(
            sq_dist <= float(eps_spatial) ** 2
        )
    else:
        try:
            kdtree = KDTree(xyz_np, metric="euclidean")
        except Exception as exc:
            raise RuntimeError(f"Failed to build k-d tree: {exc}") from exc
        row_parts = []
        col_parts = []
        query_batch = 65_536
        for start in range(0, N, query_batch):
            end = min(start + query_batch, N)
            candidates = kdtree.query_radius(
                xyz_np[start:end], r=float(eps_spatial), return_distance=False
            )
            lengths = np.fromiter((len(item) for item in candidates), dtype=np.int64)
            if int(lengths.sum()) == 0:
                continue
            rows = np.repeat(np.arange(start, end, dtype=np.int64), lengths)
            cols = np.concatenate(candidates).astype(np.int64, copy=False)
            row_parts.append(rows)
            col_parts.append(cols)
        candidate_rows = np.concatenate(row_parts) if row_parts else np.empty(0, np.int64)
        candidate_cols = np.concatenate(col_parts) if col_parts else np.empty(0, np.int64)

    if candidate_rows.size == 0:
        empty_labels = torch.full((N,), -1, dtype=torch.int32, device=xyz.device)
        empty_core = torch.zeros(N, dtype=torch.bool, device=xyz.device)
        return empty_labels, empty_core
    dot = np.einsum(
        "ij,ij->i",
        directions_np[candidate_rows],
        directions_np[candidate_cols],
    )
    direction_distance = 1.0 - (dot + 1.0) * 0.5
    color_distance = np.linalg.norm(
        colors_np[candidate_rows] - colors_np[candidate_cols], axis=1
    )
    compatible = (direction_distance <= float(eps_direction)) & (
        color_distance <= float(eps_color)
    )
    if log_scales_np is not None:
        scale_distance = np.linalg.norm(
            log_scales_np[candidate_rows] - log_scales_np[candidate_cols], axis=1
        )
        anisotropy = log_scales_np.max(axis=1) - log_scales_np.min(axis=1)
        anisotropy_distance = np.abs(
            anisotropy[candidate_rows] - anisotropy[candidate_cols]
        )
        compatible &= scale_distance <= float(eps_log_scale)
        compatible &= anisotropy_distance <= float(eps_anisotropy)
    rows = candidate_rows[compatible]
    cols = candidate_cols[compatible]
    counts = np.bincount(rows, minlength=N)
    core_np = counts >= int(min_samples)
    core_indices = np.flatnonzero(core_np)
    labels_np = np.full(N, -1, dtype=np.int64)

    if core_indices.size:
        core_lookup = np.full(N, -1, dtype=np.int64)
        core_lookup[core_indices] = np.arange(core_indices.size, dtype=np.int64)
        core_edges = core_np[rows] & core_np[cols]
        edge_rows = core_lookup[rows[core_edges]]
        edge_cols = core_lookup[cols[core_edges]]
        if coo_matrix is not None and connected_components is not None:
            adjacency = coo_matrix(
                (np.ones(edge_rows.size, dtype=np.uint8), (edge_rows, edge_cols)),
                shape=(core_indices.size, core_indices.size),
            ).tocsr()
            _, core_labels = connected_components(
                adjacency, directed=False, return_labels=True
            )
        else:
            parent = np.arange(core_indices.size, dtype=np.int64)

            def find_root(index):
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = parent[index]
                return index

            for left, right in zip(edge_rows.tolist(), edge_cols.tolist()):
                left_root = find_root(left)
                right_root = find_root(right)
                if left_root != right_root:
                    parent[right_root] = left_root
            roots = np.fromiter(
                (find_root(index) for index in range(core_indices.size)),
                dtype=np.int64,
            )
            _, core_labels = np.unique(roots, return_inverse=True)
        labels_np[core_indices] = core_labels

        border_edges = (~core_np[rows]) & core_np[cols]
        if bool(border_edges.any()):
            border_rows = rows[border_edges]
            border_labels = core_labels[core_lookup[cols[border_edges]]]
            sentinel = np.iinfo(np.int64).max
            assigned = np.full(N, sentinel, dtype=np.int64)
            np.minimum.at(assigned, border_rows, border_labels)
            valid_border = assigned != sentinel
            labels_np[valid_border] = assigned[valid_border]

    return (
        torch.from_numpy(labels_np).to(device=xyz.device, dtype=torch.long),
        torch.from_numpy(core_np).to(device=xyz.device, dtype=torch.bool),
    )


def dbscan_bfs_expand(
    start_idx: int,
    cluster_id: int,
    cluster_ids: torch.Tensor,
    is_core: torch.Tensor,
    compatible_mask: torch.BoolTensor,
    visited: torch.Tensor,
    queue: List[int]
) -> None:
    """
    Helper function for single-step BFS expansion in multi-criteria DBSCAN.
    
    Expands cluster from start_idx using pre-computed compatibility matrix.
    Modifies cluster_ids array in-place and updates visited/queue state.
    
    This separate function enables integration with pre-computed neighbor masks
    for efficiency when called repeatedly.
    
    Args:
        start_idx: Index of starting (core) point for cluster expansion
        cluster_id: Cluster label to assign to all members
        cluster_ids: [N] output tensor, modified in-place
        is_core: [N] boolean tensor identifying core points
        compatible_mask: [N, N] boolean matrix where mask[i,j]=True iff j is neighbor of i
        visited: [N] boolean tensor tracking clustered points
        queue: List[int] mutable queue for BFS (modified in-place)
        
    Note:
        This function assumes compatible_mask has already been computed with all three
        criteria (spatial, directional, color). For efficiency, use 
        `multi_criteria_neighbors_mask` to precompute the full matrix.
    """
    
    N = cluster_ids.shape[0]
    if start_idx < 0 or start_idx >= N:
        return
    
    # Mark start as visited and assign cluster
    cluster_ids[start_idx] = cluster_id
    visited[start_idx] = True
    
    # Add to queue
    queue.append(start_idx)
    
    # BFS loop
    while queue:
        current = queue.pop(0)
        
        # Get neighbors via compatible mask
        neighbors = compatible_mask[current]
        
        for neighbor in range(N):
            if not neighbors[neighbor]:
                continue
            
            if neighbor == current:
                continue
            
            if cluster_ids[neighbor] >= 0:
                continue  # Already assigned to some cluster
            
            if not is_core[neighbor]:
                continue  # Can't expand through border points
            
            # Assign and enqueue
            cluster_ids[neighbor] = cluster_id
            visited[neighbor] = True
            queue.append(neighbor)


if __name__ == "__main__":
    # Test implementation
    torch.manual_seed(42)
    
    print("Testing multi-criteria DBSCAN...")
    
    # Create synthetic 3-blob dataset
    N_per_blob = 50
    centers = [
        torch.tensor([0.0, 0.0, 0.0]),
        torch.tensor([10.0, 0.0, 0.0]),
        torch.tensor([0.0, 10.0, 0.0])
    ]
    
    xyz_list = []
    colors_list = []
    dirs_list = []
    
    for i, center in enumerate(centers):
        blob_size = 0.1
        
        # Generate points in blob
        blob_xyz = center + blob_size * torch.randn(N_per_blob, 3)
        xyz_list.append(blob_xyz)
        
        # Distinct colors per blob (red, green, blue)
        base_color = torch.tensor([i, 0, 0]) / 3.0
        blob_colors = base_color + 0.1 * torch.rand(N_per_blob, 3)
        blob_colors = torch.clamp(blob_colors, 0, 1)
        colors_list.append(blob_colors)
        
        # Same direction for all points (x-axis)
        blob_dirs = torch.tensor([1.0, 0.0, 0.0]).repeat(N_per_blob, 1)
        dirs_list.append(blob_dirs)
    
    xyz = torch.cat(xyz_list, dim=0)
    colors = torch.cat(colors_list, dim=0)
    dirs = torch.cat(dirs_list, dim=0)
    
    print(f"\nDataset: {xyz.shape[0]} Gaussians in 3 blobs")
    
    # Run DBSCAN with parameters matching synthetic structure
    cluster_ids, is_core = multi_criteria_dbscan(
        xyz, colors, dirs,
        eps_spatial=0.3,    # Larger than blob size (0.1)
        eps_direction=0.0,  # All same direction
        eps_color=0.2,      # Allow small color variation
        min_samples=5       # Reasonable threshold
    )
    
    # Evaluate results
    unique_clusters = set(cluster_ids[cluster_ids >= 0].unique().tolist())
    n_noise = (cluster_ids < 0).sum().item()
    
    print(f"\nResults:")
    print(f"  Clusters found: {len(unique_clusters)} (expected: 2-3)")
    print(f"  Noise points: {n_noise} out of {N_per_blob*3}")
    
    # Verify intra-cluster homogeneity
    correct_assignment = 0
    total_points = 0
    for expected_cluster in range(3):
        members = (cluster_ids == expected_cluster).nonzero(as_tuple=True)[0]
        if len(members) == 0:
            continue
        
        # Check if members come from same blob (by spatial proximity to expected center)
        for idx in members:
            dist_to_center = torch.abs(xyz[idx] - centers[expected_cluster]).norm()
            if dist_to_center < 0.5:
                correct_assignment += 1
            total_points += 1
    
    if total_points > 0:
        accuracy = correct_assignment / total_points
        print(f"  Assignment accuracy: {accuracy:.2%}")
    
    # Test compatibility mask
    from utils.clustering_utils import multi_criteria_neighbors_mask
    
    compat_mask = multi_criteria_neighbors_mask(
        xyz, xyz, dirs, dirs, colors, colors,
        eps_spatial=0.3, eps_direction=0.0, eps_color=0.2
    )
    
    print(f"\nCompatibility matrix shape: {compat_mask.shape}")
    print(f"Diagonal should be all True: {compat_mask.diagonal().all().item()}")
    
    # Count neighbors per point
    avg_neighbors = compat_mask.float().mean(dim=1).mean().item()
    print(f"Average neighbors per point: {avg_neighbors:.1f}")
    
    print("\n✓ DBSCAN test completed!")
