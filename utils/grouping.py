#
# change-splatting: Representative-Residual grouping utilities
# Stage 2: group inheritance, tenure, FastGS-style VCP footprint, demotion.
# Euclidean pipeline for nuclei is unchanged from Stage 1.
#
# Euclidean pipeline:
#   subsample -> FPS seeds -> Voronoi -> centroid-snap medoid -> Voronoi
#   -> compact so each occupied group has exactly one representative.
#

import torch

_FAISS_AVAILABLE = None


def subsample_indices(xyz, n_candidates):
    """Deterministic spatial stride. No rendering error, no RNG."""
    N = xyz.shape[0]
    if n_candidates is None or n_candidates <= 0 or N <= n_candidates:
        return torch.arange(N, device=xyz.device, dtype=torch.long)
    key = xyz[:, 0] * (2.0 ** 20) + xyz[:, 1] * (2.0 ** 10) + xyz[:, 2]
    order = torch.argsort(key)
    step = float(N) / float(n_candidates)
    pick = (torch.arange(n_candidates, device=xyz.device, dtype=xyz.dtype) * step).long()
    pick = pick.clamp(0, N - 1)
    return torch.unique(order[pick])


def euclidean_fps(xyz, n_samples):
    """Farthest Point Sampling. Start at the point closest to the cloud centroid."""
    N = xyz.shape[0]
    n_samples = int(min(max(n_samples, 1), N))
    selected = torch.empty(n_samples, dtype=torch.long, device=xyz.device)
    centroid = xyz.mean(dim=0)
    min_dist = (xyz - centroid).square().sum(dim=1)
    selected[0] = torch.argmin(min_dist)
    min_dist = torch.full((N,), float("inf"), device=xyz.device, dtype=xyz.dtype)
    for i in range(1, n_samples):
        last = xyz[selected[i - 1]]
        dist = (xyz - last).square().sum(dim=1)
        min_dist = torch.minimum(min_dist, dist)
        selected[i] = torch.argmax(min_dist)
    return selected


def assign_nearest(xyz, rep_xyz, knn_backend="faiss", chunk_rows=4096):
    """Voronoi assignment: each point -> index of nearest representative. [N] long."""
    N = xyz.shape[0]
    R = rep_xyz.shape[0]
    if R == 0:
        raise ValueError("assign_nearest requires at least one representative")
    global _FAISS_AVAILABLE
    if knn_backend == "faiss" and xyz.is_cuda and _FAISS_AVAILABLE is not False:
        try:
            import faiss
            res = faiss.StandardGpuResources()
            index = faiss.GpuIndexFlatL2(res, 3)
            index.add(rep_xyz.detach().float().contiguous().cpu().numpy())
            _d, ids = index.search(xyz.detach().float().contiguous().cpu().numpy(), 1)
            _FAISS_AVAILABLE = True
            return torch.from_numpy(ids[:, 0].copy()).to(device=xyz.device, dtype=torch.long)
        except Exception:
            _FAISS_AVAILABLE = False
    # Double-chunked exact L2; peak temp is [chunk_rows, chunk_rows].
    out = torch.empty(N, dtype=torch.long, device=xyz.device)
    for start in range(0, N, chunk_rows):
        end = min(start + chunk_rows, N)
        query = xyz[start:end]
        best = torch.full((end - start,), float("inf"), device=xyz.device, dtype=xyz.dtype)
        arg = torch.zeros(end - start, dtype=torch.long, device=xyz.device)
        for r0 in range(0, R, chunk_rows):
            r1 = min(r0 + chunk_rows, R)
            dist = (query.unsqueeze(1) - rep_xyz[r0:r1].unsqueeze(0)).square().sum(dim=2)
            val, idx = dist.min(dim=1)
            better = val < best
            best = torch.where(better, val, best)
            arg = torch.where(better, idx + r0, arg)
        out[start:end] = arg
    return out


def select_medoids(xyz, group_id, opacity=None, min_opacity=0.01):
    """Per-group centroid snap: nearest existing member, preferring opacity >= min.

    Returns:
        rep_idx: [R] long, value N means the group is empty
        counts: [R] long
    """
    device = xyz.device
    N = xyz.shape[0]
    group_id = group_id.long()
    R = int(group_id.max().item()) + 1 if N > 0 else 0
    if R == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty

    counts = torch.bincount(group_id, minlength=R)
    sum_xyz = torch.zeros((R, 3), device=device, dtype=xyz.dtype)
    sum_xyz.scatter_add_(0, group_id.unsqueeze(1).expand(-1, 3), xyz)
    centroid = sum_xyz / counts.clamp(min=1).unsqueeze(1).to(xyz.dtype)
    dist = (xyz - centroid[group_id]).square().sum(dim=1)

    if opacity is None:
        opacity = torch.ones(N, device=device, dtype=xyz.dtype)
    else:
        opacity = opacity.reshape(-1).to(device=device, dtype=xyz.dtype)
    eligible = opacity >= float(min_opacity)
    elig_count = torch.bincount(group_id, weights=eligible.to(xyz.dtype), minlength=R)
    has_eligible = elig_count > 0
    dist_sel = dist.clone()
    dist_sel[(~eligible) & has_eligible[group_id]] = torch.inf

    min_dist = torch.full((R,), float("inf"), device=device, dtype=dist.dtype)
    min_dist.scatter_reduce_(0, group_id, dist_sel, reduce="amin", include_self=False)
    is_min = torch.isfinite(dist_sel) & (dist_sel == min_dist[group_id])
    idx = torch.arange(N, device=device, dtype=torch.long)
    idx_masked = torch.where(is_min, idx, torch.full((N,), N, device=device, dtype=torch.long))
    rep_idx = torch.full((R,), N, dtype=torch.long, device=device)
    rep_idx.scatter_reduce_(0, group_id, idx_masked, reduce="amin", include_self=False)
    return rep_idx, counts


def _compact_groups(xyz, group_id, opacity, min_opacity):
    """Drop empty groups, reindex to 0..K-1, one medoid per occupied group."""
    N = xyz.shape[0]
    group_id = group_id.long()
    if N == 0:
        empty_mask = torch.zeros(0, dtype=torch.uint8, device=xyz.device)
        empty_id = torch.zeros(0, dtype=torch.int32, device=xyz.device)
        empty_rep = torch.zeros(0, dtype=torch.long, device=xyz.device)
        return empty_mask, empty_id, empty_rep

    unique_ids, inverse = torch.unique(group_id, return_inverse=True)
    group_id = inverse
    rep_idx, counts = select_medoids(xyz, group_id, opacity, min_opacity)
    valid = (counts > 0) & (rep_idx < N)
    if not bool(valid.all()) or int(valid.sum().item()) != unique_ids.numel():
        keep = torch.nonzero(valid, as_tuple=False).view(-1)
        remap = torch.full((group_id.max().item() + 1,), -1, dtype=torch.long, device=xyz.device)
        remap[keep] = torch.arange(keep.numel(), device=xyz.device, dtype=torch.long)
        group_id = remap[group_id]
        rep_idx = rep_idx[keep]
    else:
        rep_idx = rep_idx[valid]

    rep_mask = torch.zeros(N, dtype=torch.uint8, device=xyz.device)
    if rep_idx.numel() > 0:
        rep_mask[rep_idx] = 1
    return rep_mask, group_id.to(torch.int32), rep_idx


def build_groups(xyz, opacity=None, rep_ratio=0.0625, fps_candidates=32768,
                 min_opacity=0.01, knn_backend="faiss", max_reps=8192):
    """Partition Gaussians and pick one existing primitive per group as representative.

    Returns:
        rep_mask: [N] uint8, 1 iff this Gaussian is its group's representative
        group_id: [N] int32, compact ids in 0..K-1
        rep_idx: [K] long, Gaussian index of each representative
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz must have shape [N, 3]")
    N = xyz.shape[0]
    if N == 0:
        return _compact_groups(xyz, torch.zeros(0, dtype=torch.long, device=xyz.device),
                               opacity, min_opacity)

    R = int(round(N * float(rep_ratio)))
    R = max(1, min(N, R, int(max_reps)))
    cand_idx = subsample_indices(xyz, fps_candidates)
    n_seed = min(R, int(cand_idx.numel()))
    seed_local = euclidean_fps(xyz[cand_idx], n_seed)
    seed_idx = cand_idx[seed_local]
    group_id = assign_nearest(xyz, xyz[seed_idx], knn_backend=knn_backend)
    rep_idx, counts = select_medoids(xyz, group_id, opacity, min_opacity)
    keep = (counts > 0) & (rep_idx < N)
    rep_idx = rep_idx[keep]
    if rep_idx.numel() == 0:
        rep_idx = torch.zeros(1, dtype=torch.long, device=xyz.device)
    group_id = assign_nearest(xyz, xyz[rep_idx], knn_backend=knn_backend)
    return _compact_groups(xyz, group_id, opacity, min_opacity)


def repair_missing_representatives(xyz, group_id, rep_mask, opacity=None, min_opacity=0.01):
    """If a group still has members but lost its representative, promote a medoid.

    Returns:
        rep_mask, group_id, newly_promoted indices [K]
    """
    empty = torch.zeros(0, dtype=torch.long, device=xyz.device)
    N = xyz.shape[0]
    if N == 0:
        return rep_mask, group_id.to(torch.int32), empty
    group_id = group_id.long()
    R = int(group_id.max().item()) + 1
    counts = torch.bincount(group_id, minlength=R)
    has_rep = torch.zeros(R, dtype=torch.bool, device=xyz.device)
    rep_pos = torch.nonzero(rep_mask.reshape(-1).bool(), as_tuple=False).view(-1)
    if rep_pos.numel() > 0:
        has_rep.scatter_(0, group_id[rep_pos],
                         torch.ones(rep_pos.numel(), dtype=torch.bool, device=xyz.device))
    missing = (~has_rep) & (counts > 0)
    if not bool(missing.any()):
        return rep_mask, group_id.to(torch.int32), empty
    new_reps, _ = select_medoids(xyz, group_id, opacity, min_opacity)
    pick = new_reps[missing]
    pick = pick[pick < N]
    out_mask = rep_mask.clone()
    if pick.numel() > 0:
        out_mask[pick] = 1
    return out_mask, group_id.to(torch.int32), pick


def group_size_stats(group_id):
    """Return n_groups, min, mean, max over occupied groups."""
    if group_id.numel() == 0:
        return 0, 0, 0.0, 0
    counts = torch.bincount(group_id.long())
    counts = counts[counts > 0]
    if counts.numel() == 0:
        return 0, 0, 0.0, 0
    return (
        int(counts.numel()),
        int(counts.min().item()),
        float(counts.float().mean().item()),
        int(counts.max().item()),
    )


def labels_are_consistent(rep_mask, group_id, n_points=None):
    """Stage-1 invariants: lengths match, compact ids, one rep per occupied group."""
    if n_points is not None and int(rep_mask.shape[0]) != int(n_points):
        return False
    if int(rep_mask.shape[0]) != int(group_id.shape[0]):
        return False
    if rep_mask.numel() == 0:
        return True
    gid = group_id.long()
    if int(gid.min().item()) < 0:
        return False
    R = int(gid.max().item()) + 1
    counts = torch.bincount(gid, minlength=R)
    n_rep = torch.bincount(gid[rep_mask.reshape(-1).bool()], minlength=R)
    occupied = counts > 0
    if bool((n_rep[occupied] != 1).any()):
        return False
    if bool((n_rep[~occupied] != 0).any()):
        return False
    return True
