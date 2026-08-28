#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import copy
import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
import json
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH, SH2RGB
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
except:
    pass

class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree, optimizer_type="default"):
        self.active_sh_degree = 0
        self.optimizer_type = optimizer_type
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.geometry_group_id = torch.empty(0, dtype=torch.int32)
        self.geometry_is_cluster = torch.empty(0, dtype=torch.bool)
        # Frozen Representative--Residual layout used by QAT and the final codec.
        self.rr_group_id = torch.empty(0, dtype=torch.int32)
        self.rr_is_representative = torch.empty(0, dtype=torch.bool)
        self.rr_layout_active = False
        # Last known four-state label per point.  Densification propagates the
        # parent's label so RRGS3 mask regularization remains state-aware.
        self.compression_state_id = torch.empty(0, dtype=torch.int64)
        self._rr_qat_proxy = None
        self.rr_rate_stats = {}
        self.rr_paper_qat = None
        self.rr_paper_aux_loss = torch.tensor(0.0)
        self.rr_v3_qat = None
        self.rr_v3_losses = {}
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.geometry_group_id,
            self.geometry_is_cluster,
            self.rr_group_id,
            self.rr_is_representative,
            self.rr_layout_active,
            None if self.rr_paper_qat is None else self.rr_paper_qat.export_state(),
            None if self.rr_v3_qat is None else self.rr_v3_qat.export_state(),
            self.compression_state_id,
        )
    
    def restore(self, model_args, training_args):
        core = model_args[:14]
        (self.active_sh_degree,
        self._xyz,
        self._features_dc,
        self._features_rest,
        self._scaling,
        self._rotation,
        self._opacity,
        self.max_radii2D,
        xyz_gradient_accum,
        denom,
        opt_dict,
        self.spatial_lr_scale,
        geometry_group_id,
        geometry_is_cluster) = core
        self.geometry_group_id = geometry_group_id.to(torch.int32)
        self.geometry_is_cluster = geometry_is_cluster.bool()
        if len(model_args) >= 16:
            self.rr_group_id = model_args[14].to(torch.int32)
            self.rr_is_representative = model_args[15].bool()
            self.rr_layout_active = bool(model_args[16]) if len(model_args) >= 17 else False
        else:
            self.rr_group_id = torch.arange(
                self._xyz.shape[0], dtype=torch.int32, device=self._xyz.device
            )
            self.rr_is_representative = torch.ones(
                self._xyz.shape[0], dtype=torch.bool, device=self._xyz.device
            )
            self.rr_layout_active = False
        requested_codec = getattr(training_args, "rr_codec", "paper")
        paper_state = model_args[17] if len(model_args) >= 18 else None
        v3_state = model_args[18] if len(model_args) >= 19 else None
        self.compression_state_id = (
            model_args[19].long() if len(model_args) >= 20
            else torch.full(
                (self._xyz.shape[0],), 2, dtype=torch.long,
                device=self._xyz.device,
            )
        )
        # An RRGS2 checkpoint is a valid RRGS3 migration source: retain its
        # Gaussian tensors/layout, but never attach its obsolete QAT module.
        if paper_state is not None and requested_codec != "rrgs3":
            from utils.rr_paper_qat import PaperAppearanceQAT
            self.rr_paper_qat = PaperAppearanceQAT.from_state(
                paper_state, self._xyz.device
            ).to(self._xyz.device)
        if v3_state is not None and requested_codec == "rrgs3":
            from utils.rr_ecvq import RRGS3QAT
            self.rr_v3_qat = RRGS3QAT.from_state(
                v3_state, self._xyz.device
            ).to(self._xyz.device)
        self._validate_geometry_groups()
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        optimizer_state = opt_dict
        if requested_codec == "rrgs3" and paper_state is not None and v3_state is None:
            optimizer_state = copy.deepcopy(opt_dict)
            removed_ids = set()
            retained_groups = []
            for group in optimizer_state["param_groups"]:
                if group.get("name") == "rr_paper":
                    removed_ids.update(group["params"])
                else:
                    retained_groups.append(group)
            optimizer_state["param_groups"] = retained_groups
            for parameter_id in removed_ids:
                optimizer_state["state"].pop(parameter_id, None)
        elif paper_state is not None and "keep_logits" not in paper_state:
            # RRGS2 checkpoints created before learned keep gates contain one
            # fewer parameter in the paper optimizer group. Insert an empty
            # state slot while preserving every existing Adam moment.
            optimizer_state = copy.deepcopy(opt_dict)
            paper_groups = [
                group for group in optimizer_state["param_groups"]
                if group.get("name") == "rr_paper"
            ]
            if len(paper_groups) == 1 and len(paper_groups[0]["params"]) == 5:
                all_ids = [
                    parameter_id
                    for group in optimizer_state["param_groups"]
                    for parameter_id in group["params"]
                ]
                paper_groups[0]["params"].insert(1, max(all_ids, default=-1) + 1)
        if (
            v3_state is not None and requested_codec == "rrgs3"
            and "leaf_mask" not in v3_state
        ):
            optimizer_state = copy.deepcopy(optimizer_state)
            current_groups = self.optimizer.state_dict()["param_groups"]
            group_template = next(
                group for group in current_groups
                if group.get("name") == "rr_v3_group_mask"
            )
            optimizer_state["param_groups"].append(copy.deepcopy(group_template))
        self.optimizer.load_state_dict(optimizer_state)

    @property
    def get_scaling(self):
        if self._rr_qat_proxy is not None:
            return self._rr_qat_proxy["scaling"]
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        if self._rr_qat_proxy is not None:
            return self._rr_qat_proxy["rotation"]
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        if self._rr_qat_proxy is not None:
            return self._rr_qat_proxy["xyz"]
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self.get_features_dc
        features_rest = self.get_features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        if self._rr_qat_proxy is not None:
            return self._rr_qat_proxy["features_dc"]
        return self._features_dc
    
    @property
    def get_features_rest(self):
        if self._rr_qat_proxy is not None:
            return self._rr_qat_proxy["features_rest"]
        return self._features_rest
    
    @property
    def get_opacity(self):
        raw = self._opacity
        if self._rr_qat_proxy is not None:
            raw = self._rr_qat_proxy["opacity_raw"]
            if "opacity_gate" in self._rr_qat_proxy:
                return self.opacity_activation(raw) * self._rr_qat_proxy["opacity_gate"]
        return self.opacity_activation(raw)
    
    @property
    def get_exposure(self):
        return self._exposure

    def get_exposure_from_name(self, image_name):
        if self.pretrained_exposures is None:
            return self._exposure[self.exposure_mapping[image_name]]
        else:
            return self.pretrained_exposures[image_name]
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self.get_rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    def create_from_pcd(self, pcd : BasicPointCloud, cam_infos : int, spatial_lr_scale : float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[...,None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = self.inverse_opacity_activation(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.exposure_mapping = {cam_info.image_name: idx for idx, cam_info in enumerate(cam_infos)}
        self.pretrained_exposures = None
        exposure = torch.eye(3, 4, device="cuda")[None].repeat(len(cam_infos), 1, 1)
        self._exposure = nn.Parameter(exposure.requires_grad_(True))

        self.geometry_group_id = torch.arange(
            self.get_xyz.shape[0], dtype=torch.int32, device="cuda"
        )
        self.geometry_is_cluster = torch.zeros(
            self.get_xyz.shape[0], dtype=torch.bool, device="cuda"
        )
        self.rr_group_id = torch.arange(
            self.get_xyz.shape[0], dtype=torch.int32, device="cuda"
        )
        self.rr_is_representative = torch.ones(
            self.get_xyz.shape[0], dtype=torch.bool, device="cuda"
        )
        self.rr_layout_active = False
        self.compression_state_id = torch.full(
            (self.get_xyz.shape[0],), 2, dtype=torch.long, device="cuda"
        )

    def _grouping_inputs(self):
        colors = torch.clamp(SH2RGB(self._features_dc[:, 0, :].detach()), 0.0, 1.0)
        return (
            self.get_xyz.detach(),
            colors,
            self.get_scaling.detach(),
            self.get_rotation.detach(),
        )

    def regroup_geometry(self, config=None, visibility_signatures=None):
        """Refresh the full-cloud DBSCAN geometry assignment."""
        from utils.grouping import build_geometry_groups
        with torch.no_grad():
            inputs = self._grouping_inputs()
            geometry = build_geometry_groups(
                inputs[0], inputs[1], inputs[2], inputs[3], config=config,
                visibility_signatures=visibility_signatures,
            )
            self.geometry_group_id = geometry.geometry_group_id
            self.geometry_is_cluster = geometry.geometry_is_cluster
            self._validate_geometry_groups()
        return geometry.stats

    def _validate_geometry_groups(self):
        n_points = int(self._xyz.shape[0])
        if int(self.geometry_group_id.shape[0]) != n_points:
            raise RuntimeError("geometry_group_id length does not match Gaussian count")
        if int(self.geometry_is_cluster.shape[0]) != n_points:
            raise RuntimeError("geometry_is_cluster length does not match Gaussian count")
        if n_points > 0 and bool((self.geometry_group_id < 0).any()):
            raise RuntimeError("geometry_group_id must cover every Gaussian")
        if int(self.rr_group_id.shape[0]) != n_points:
            raise RuntimeError("rr_group_id length does not match Gaussian count")
        if int(self.rr_is_representative.shape[0]) != n_points:
            raise RuntimeError("rr_is_representative length does not match Gaussian count")
        if int(self.compression_state_id.shape[0]) != n_points:
            raise RuntimeError("compression_state_id length does not match Gaussian count")

    def has_rr_layout(self):
        if not self.rr_layout_active:
            return False
        n = int(self._xyz.shape[0])
        if n == 0 or int(self.rr_group_id.shape[0]) != n:
            return False
        groups = torch.unique(self.rr_group_id)
        if not bool(groups.numel()) or not torch.equal(
            groups.long(), torch.arange(groups.numel(), device=groups.device)
        ):
            return False
        representative_counts = torch.bincount(
            self.rr_group_id[self.rr_is_representative].long(),
            minlength=int(groups.numel()),
        )
        return bool((representative_counts == 1).all())

    def build_rr_layout(self, min_size=8, max_size=32):
        """Freeze the exact codec groups and representatives for QAT."""
        from utils.rr_codec import build_codec_groups, robust_representative
        with torch.no_grad():
            xyz = self._xyz.detach().cpu().numpy()
            scale = self._scaling.detach().cpu().numpy()
            rotation = self.rotation_activation(self._rotation).detach().cpu().numpy()
            dc = self._features_dc[:, 0, :].detach().cpu().numpy()
            groups = build_codec_groups(
                xyz,
                self.geometry_group_id.detach().cpu().numpy(),
                self.geometry_is_cluster.detach().cpu().numpy(),
                min_size,
                max_size,
            )
            rr_group_id_np = np.empty(len(xyz), dtype=np.int32)
            rr_is_representative_np = np.zeros(len(xyz), dtype=np.bool_)
            for group_number, members in enumerate(groups):
                rr_group_id_np[members] = group_number
                representative = robust_representative(
                    members, xyz, scale, rotation, dc
                )
                rr_is_representative_np[representative] = True
            self.rr_group_id = torch.from_numpy(rr_group_id_np).to(self._xyz.device)
            self.rr_is_representative = torch.from_numpy(
                rr_is_representative_np
            ).to(self._xyz.device)
            self.rr_layout_active = True
        self._validate_geometry_groups()
        return {
            "n_groups": len(groups),
            "n_representatives": int(rr_is_representative_np.sum()),
        }

    def enable_rr_qat(self, config, estimate_rate=True):
        """Install one differentiable quantized proxy for the next render."""
        from utils.rr_qat import build_rr_qat_proxy
        if not self.has_rr_layout():
            raise RuntimeError("RR QAT requires a frozen representative layout")
        proxy, rate_stats = build_rr_qat_proxy(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest, self._opacity,
            self.rr_group_id.long(), self.rr_is_representative, config,
            estimate_rate=estimate_rate,
        )
        self._rr_qat_proxy = proxy
        self.rr_rate_stats = rate_stats
        return rate_stats

    def initialize_rr_paper_qat(
        self, preset="quality", codebook_size=256, rate_sample_size=16384
    ):
        """Freeze a three-level actual-Gaussian context and initialize SH RVQ."""
        from utils.rr_paper_codec import PaperCodecConfig, build_explicit_hierarchy
        from utils.rr_paper_qat import PaperAppearanceQAT, PaperQATConfig
        with torch.no_grad():
            model = {
                "xyz": self._xyz.detach().cpu().numpy(),
                "dc": self._features_dc[:, 0, :].detach().cpu().numpy(),
                "rest": self._features_rest.detach().transpose(1, 2).reshape(
                    self._xyz.shape[0], -1
                ).cpu().numpy(),
                "opacity": self._opacity.detach().cpu().numpy(),
                "scale": self._scaling.detach().cpu().numpy(),
                "rotation": self.rotation_activation(self._rotation).detach().cpu().numpy(),
            }
            hierarchy = build_explicit_hierarchy(
                model, PaperCodecConfig.for_preset(preset)
            )
            order = hierarchy["order"]
            parent_original = np.full(len(order), -1, dtype=np.int64)
            child = hierarchy["parents"] >= 0
            parent_original[order[child]] = order[hierarchy["parents"][child]]
            kinds_original = np.empty(len(order), dtype=np.int64)
            kinds_original[order] = hierarchy["kinds"].astype(np.int64)
            parents = torch.from_numpy(parent_original).to(self._xyz.device)
            kinds = torch.from_numpy(kinds_original).to(self._xyz.device)
        paper_config = PaperQATConfig(
            preset=preset, codebook_size=codebook_size,
            rate_sample_size=rate_sample_size,
        )
        self.rr_paper_qat = PaperAppearanceQAT.initialize(
            self._features_rest, parents, kinds, paper_config
        ).to(self._xyz.device)
        return {
            "n_roots": int((kinds == 0).sum().item()),
            "n_representatives": int((kinds <= 1).sum().item()),
            "sh_rank": self.rr_paper_qat.rank,
            "rvq_stages": self.rr_paper_qat.stages,
        }

    def attach_rr_paper_optimizer(self, learning_rate):
        if self.rr_paper_qat is None or self.optimizer is None:
            return
        expected = list(self.rr_paper_qat.parameters())
        existing = [
            group for group in self.optimizer.param_groups
            if group.get("name") == "rr_paper"
        ]
        if existing:
            if len(existing) != 1 or [id(value) for value in existing[0]["params"]] != [
                id(value) for value in expected
            ]:
                raise RuntimeError(
                    "restored rr_paper optimizer group does not reference the active QAT module"
                )
            return
        self.optimizer.add_param_group({
            "params": expected,
            "lr": float(learning_rate),
            "name": "rr_paper",
        })

    def enable_rr_paper_qat(self, config, estimate_rate=True):
        if self.rr_paper_qat is None:
            raise RuntimeError("paper QAT state is not initialized")
        from utils.rr_qat import build_hierarchical_rr_qat_proxy
        proxy, rate_stats = build_hierarchical_rr_qat_proxy(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest, self._opacity,
            self.rr_paper_qat.parents, self.rr_paper_qat.kinds, config,
            estimate_rate=estimate_rate,
        )
        self._rr_qat_proxy = proxy
        appearance = self.rr_paper_qat(
            self._features_rest, estimate_rate=estimate_rate
        )
        scalar_rest_bits = rate_stats["streams"]["features_rest"]
        active_fraction = appearance["active_probability"].mean()
        header_bits = rate_stats["constant_bits"]
        scalar_variable_bits = (
            rate_stats["bits"] - rate_stats["constant_bits"] - scalar_rest_bits
        )
        paper_bits = (
            appearance["rate_bits"] + appearance["stage_count_bits"]
            + appearance["fixed_side_bits"]
        )
        total_bits = header_bits + active_fraction * scalar_variable_bits + paper_bits
        rate_stats["bits"] = total_bits
        rate_stats["bits_per_gaussian"] = total_bits / float(self._xyz.shape[0])
        rate_stats["geometry_bits"] = active_fraction * rate_stats["geometry_bits"]
        rate_stats["appearance_bits"] = (
            active_fraction * (rate_stats["appearance_bits"] - scalar_rest_bits)
            + paper_bits
        )
        rate_stats["constant_bits"] = (
            rate_stats["constant_bits"] + appearance["fixed_side_bits"]
        )
        rate_stats["streams"]["features_rest"] = paper_bits
        rate_stats["streams"]["rvq_indices"] = appearance["rate_bits"]
        rate_stats["streams"]["rvq_stage_counts"] = appearance["stage_count_bits"]
        rate_stats["streams"]["paper_side_information"] = appearance["fixed_side_bits"]
        self._rr_qat_proxy["features_rest"] = appearance["features_rest"]
        self._rr_qat_proxy["opacity_gate"] = appearance["keep_gate"].unsqueeze(1)
        self.rr_paper_aux_loss = appearance["commitment_loss"]
        self.rr_rate_stats = rate_stats
        return rate_stats

    def save_rr_paper_state(self, model_path):
        if self.rr_paper_qat is None:
            return None
        output = os.path.join(model_path, "rr_paper_state.pt")
        torch.save(self.rr_paper_qat.export_state(), output)
        return output

    def initialize_rr_v3_qat(self, config, state_ids=None):
        """Initialize learned residual codebooks on the frozen RR hierarchy."""
        from utils.rr_paper_codec import PaperCodecConfig, build_explicit_hierarchy
        from utils.rr_ecvq import RRGS3QAT
        with torch.no_grad():
            model = {
                "xyz": self._xyz.detach().cpu().numpy(),
                "dc": self._features_dc[:, 0, :].detach().cpu().numpy(),
                "rest": self._features_rest.detach().reshape(
                    self._xyz.shape[0], -1
                ).cpu().numpy(),
                "opacity": self._opacity.detach().cpu().numpy(),
                "scale": self._scaling.detach().cpu().numpy(),
                "rotation": self.rotation_activation(
                    self._rotation
                ).detach().cpu().numpy(),
            }
            hierarchy = build_explicit_hierarchy(
                model, PaperCodecConfig.for_preset("quality")
            )
            order = hierarchy["order"]
            parents_original = np.full(len(order), -1, dtype=np.int64)
            child = hierarchy["parents"] >= 0
            parents_original[order[child]] = order[hierarchy["parents"][child]]
            kinds_original = np.empty(len(order), dtype=np.int64)
            kinds_original[order] = hierarchy["kinds"].astype(np.int64)
            parents = torch.from_numpy(parents_original).to(self._xyz.device)
            kinds = torch.from_numpy(kinds_original).to(self._xyz.device)
            if state_ids is not None and int(state_ids.shape[0]) != len(order):
                state_ids = None
        self.rr_v3_qat = RRGS3QAT.initialize(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest,
            parents, kinds, config,
            state_ids=self.compression_state_id if state_ids is None else state_ids,
        ).to(self._xyz.device)
        return {
            "n_roots": int((kinds == 0).sum().item()),
            "n_representatives": int((kinds <= 1).sum().item()),
            "n_members": int((kinds == 2).sum().item()),
            "n_quantizers": len(self.rr_v3_qat.quantizers),
        }

    def attach_rr_v3_optimizer(self, opt):
        if self.rr_v3_qat is None or self.optimizer is None:
            return
        if any(group.get("name", "").startswith("rr_v3_") for group in self.optimizer.param_groups):
            return
        for group in self.rr_v3_qat.parameter_groups(
            opt.rr_vq_codebook_lr, opt.rr_vq_logits_lr,
            opt.rr_gs_mask_lr, opt.rr_sh_mask_lr, opt.rr_group_mask_lr,
        ):
            self.optimizer.add_param_group(group)

    def discard_rr_v3_qat(self):
        """Remove a pre-QAT module while retaining the core Adam state."""
        if self.rr_v3_qat is None:
            return
        old_parameters = set(self.rr_v3_qat.parameters())
        self.optimizer.param_groups = [
            group for group in self.optimizer.param_groups
            if not group.get("name", "").startswith("rr_v3_")
        ]
        for parameter in old_parameters:
            self.optimizer.state.pop(parameter, None)
        self.rr_v3_qat = None
        self.rr_v3_losses = {}
        self.rr_rate_stats = {}
        self.clear_rr_qat_proxy()

    def enable_rr_v3_qat(
        self, update_index=False, rate_constrained=False, estimate_rate=True,
        quantization_strength=1.0, masks_enabled=True,
    ):
        if self.rr_v3_qat is None:
            raise RuntimeError("RRGS3 QAT state is not initialized")
        result = self.rr_v3_qat(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest, self._opacity,
            update_index=update_index, rate_constrained=rate_constrained,
            estimate_rate=estimate_rate,
            quantization_strength=quantization_strength,
            masks_enabled=masks_enabled,
        )
        self._rr_qat_proxy = result["proxy"]
        self.rr_rate_stats = {
            key: value for key, value in result.items()
            if key not in ("proxy", "indices")
        }
        self.rr_v3_losses = {
            key: result[key] for key in (
                "rate_loss", "vq_loss", "gs_mask_loss", "sh_mask_loss",
                "group_mask_loss", "xyz_world_rmse", "vq_stream_losses",
            )
        }
        return result

    def reselect_rr_v3_topology(
        self, margin=0.01, rate_constrained=False,
    ):
        if self.rr_v3_qat is None:
            raise RuntimeError("RRGS3 QAT state is not initialized")
        return self.rr_v3_qat.reselect_representatives(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest,
            margin=margin, rate_constrained=rate_constrained,
        )

    def save_rr_v3_state(self, model_path):
        if self.rr_v3_qat is None:
            return None
        output = os.path.join(model_path, "rr_v3_state.pt")
        torch.save(self.rr_v3_qat.export_state(), output)
        return output

    def clear_rr_qat_proxy(self):
        self._rr_qat_proxy = None

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        if self.optimizer_type == "default":
            self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        elif self.optimizer_type == "sparse_adam":
            try:
                self.optimizer = SparseGaussianAdam(l, lr=0.0, eps=1e-15)
            except:
                # A special version of the rasterizer is required to enable sparse adam
                self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

        if self.rr_paper_qat is not None:
            self.optimizer.add_param_group({
                "params": list(self.rr_paper_qat.parameters()),
                "lr": float(getattr(training_args, "rr_context_lr", 1e-3)),
                "name": "rr_paper",
            })
        if self.rr_v3_qat is not None:
            for group in self.rr_v3_qat.parameter_groups(
                getattr(training_args, "rr_vq_codebook_lr", 2e-4),
                getattr(training_args, "rr_vq_logits_lr", 2e-3),
                getattr(training_args, "rr_gs_mask_lr", 1e-2),
                getattr(training_args, "rr_sh_mask_lr", 5e-2),
                getattr(training_args, "rr_group_mask_lr", 1e-2),
            ):
                self.optimizer.add_param_group(group)

        self.exposure_optimizer = torch.optim.Adam([self._exposure])

        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
        
        self.exposure_scheduler_args = get_expon_lr_func(training_args.exposure_lr_init, training_args.exposure_lr_final,
                                                        lr_delay_steps=training_args.exposure_lr_delay_steps,
                                                        lr_delay_mult=training_args.exposure_lr_delay_mult,
                                                        max_steps=training_args.iterations)

    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        if self.pretrained_exposures is None:
            for param_group in self.exposure_optimizer.param_groups:
                param_group['lr'] = self.exposure_scheduler_args(iteration)

        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        l.append('geometry_group_id')
        l.append('geometry_is_cluster')
        l.append('rr_group_id')
        l.append('rr_is_representative')
        l.append('rr_layout_active')
        l.append('compression_state_id')
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        geometry_group_id = self.geometry_group_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        geometry_is_cluster = self.geometry_is_cluster.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        rr_group_id = self.rr_group_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        rr_is_representative = self.rr_is_representative.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        rr_layout_active = np.full((xyz.shape[0], 1), float(self.rr_layout_active), dtype=np.float32)
        compression_state_id = self.compression_state_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        attributes = np.concatenate((
            xyz, normals, f_dc, f_rest, opacities, scale, rotation,
            geometry_group_id, geometry_is_cluster,
            rr_group_id, rr_is_representative,
            rr_layout_active,
            compression_state_id,
        ), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path, use_train_test_exp = False):
        plydata = PlyData.read(path)
        if use_train_test_exp:
            exposure_file = os.path.join(os.path.dirname(path), os.pardir, os.pardir, "exposure.json")
            if os.path.exists(exposure_file):
                with open(exposure_file, "r") as f:
                    exposures = json.load(f)
                self.pretrained_exposures = {image_name: torch.FloatTensor(exposures[image_name]).requires_grad_(False).cuda() for image_name in exposures}
                print(f"Pretrained exposures loaded.")
            else:
                print(f"No exposure to be loaded at {exposure_file}")
                self.pretrained_exposures = None

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        names = {p.name for p in plydata.elements[0].properties}
        if "geometry_group_id" in names and "geometry_is_cluster" in names:
            geometry_group_id = np.asarray(
                plydata.elements[0]["geometry_group_id"]
            )[..., np.newaxis].astype(np.float32)
            geometry_is_cluster = np.asarray(
                plydata.elements[0]["geometry_is_cluster"]
            )[..., np.newaxis].astype(np.float32)
        else:
            geometry_group_id = np.arange(xyz.shape[0], dtype=np.float32).reshape(-1, 1)
            geometry_is_cluster = np.zeros((xyz.shape[0], 1), dtype=np.float32)
        if "rr_group_id" in names and "rr_is_representative" in names:
            rr_group_id = np.asarray(
                plydata.elements[0]["rr_group_id"]
            )[..., np.newaxis].astype(np.float32)
            rr_is_representative = np.asarray(
                plydata.elements[0]["rr_is_representative"]
            )[..., np.newaxis].astype(np.float32)
            rr_layout_active = (
                "rr_layout_active" in names
                and bool(np.asarray(plydata.elements[0]["rr_layout_active"]).all())
            )
        else:
            rr_group_id = np.arange(xyz.shape[0], dtype=np.float32).reshape(-1, 1)
            rr_is_representative = np.ones((xyz.shape[0], 1), dtype=np.float32)
            rr_layout_active = False
        compression_state_id = (
            np.asarray(plydata.elements[0]["compression_state_id"])[..., np.newaxis].astype(np.float32)
            if "compression_state_id" in names
            else np.full((xyz.shape[0], 1), 2.0, dtype=np.float32)
        )
        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree
        self.geometry_group_id = torch.from_numpy(geometry_group_id).squeeze(-1).to(torch.int32).cuda()
        self.geometry_is_cluster = torch.from_numpy(geometry_is_cluster).squeeze(-1).bool().cuda()
        self.rr_group_id = torch.from_numpy(rr_group_id).squeeze(-1).to(torch.int32).cuda()
        self.rr_is_representative = torch.from_numpy(rr_is_representative).squeeze(-1).bool().cuda()
        self.rr_layout_active = rr_layout_active
        self.compression_state_id = torch.from_numpy(
            compression_state_id
        ).squeeze(-1).long().cuda()
        self._validate_geometry_groups()

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        self.rr_layout_active = False
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        if getattr(self, "tmp_radii", None) is not None and self.tmp_radii.shape[0] == valid_points_mask.shape[0]:
            self.tmp_radii = self.tmp_radii[valid_points_mask]
        self.geometry_group_id = self.geometry_group_id[valid_points_mask]
        self.geometry_is_cluster = self.geometry_is_cluster[valid_points_mask]
        self.rr_group_id = self.rr_group_id[valid_points_mask]
        self.rr_is_representative = self.rr_is_representative[valid_points_mask]
        self.compression_state_id = self.compression_state_id[valid_points_mask]
        self._validate_geometry_groups()

    def recycle_points(self, donor_indices, recipient_indices):
        """Budget-neutral split-style replacement of redundant members.

        Tensor shapes stay unchanged. Donors receive a deterministic child of
        the corresponding high-error recipient and their Adam moments are reset.
        """
        donor_indices = donor_indices.reshape(-1).long()
        recipient_indices = recipient_indices.reshape(-1).long()
        if donor_indices.numel() != recipient_indices.numel():
            raise ValueError("donor and recipient counts differ")
        if int(donor_indices.numel()) == 0:
            return 0
        if bool((donor_indices == recipient_indices).any()):
            raise ValueError("a Gaussian cannot recycle into itself")
        with torch.no_grad():
            self.rr_layout_active = False
            rotations = build_rotation(self._rotation[recipient_indices])
            local_offset = torch.zeros(
                (recipient_indices.numel(), 3), device=self._xyz.device,
                dtype=self._xyz.dtype,
            )
            local_offset[:, 0] = 0.5 * self.get_scaling[recipient_indices, 0]
            offset = torch.bmm(rotations, local_offset.unsqueeze(-1)).squeeze(-1)
            self._xyz.data[donor_indices] = self._xyz.data[recipient_indices] + offset
            self._features_dc.data[donor_indices] = self._features_dc.data[recipient_indices]
            self._features_rest.data[donor_indices] = self._features_rest.data[recipient_indices]
            self._opacity.data[donor_indices] = self._opacity.data[recipient_indices]
            self._scaling.data[donor_indices] = self.scaling_inverse_activation(
                self.get_scaling[recipient_indices] / 1.6
            )
            self._rotation.data[donor_indices] = self._rotation.data[recipient_indices]
            self.geometry_group_id[donor_indices] = self.geometry_group_id[recipient_indices]
            self.geometry_is_cluster[donor_indices] = self.geometry_is_cluster[recipient_indices]
            self.rr_group_id[donor_indices] = self.rr_group_id[recipient_indices]
            self.rr_is_representative[donor_indices] = False
            self.compression_state_id[donor_indices] = self.compression_state_id[recipient_indices]
            self.xyz_gradient_accum[donor_indices] = 0
            self.denom[donor_indices] = 0
            self.max_radii2D[donor_indices] = 0
            if self.optimizer is not None:
                for param_group in self.optimizer.param_groups:
                    parameter = param_group["params"][0]
                    state = self.optimizer.state.get(parameter)
                    if state is None:
                        continue
                    for state_name in ("exp_avg", "exp_avg_sq"):
                        value = state.get(state_name)
                        if value is not None and value.shape[0] == self.get_xyz.shape[0]:
                            value[donor_indices] = 0
        self._validate_geometry_groups()
        return int(donor_indices.numel())

    def snapshot_points(self, indices):
        indices = indices.reshape(-1).long()
        snapshot = {
            "indices": indices.clone(),
            "xyz": self._xyz.data[indices].clone(),
            "f_dc": self._features_dc.data[indices].clone(),
            "f_rest": self._features_rest.data[indices].clone(),
            "opacity": self._opacity.data[indices].clone(),
            "scaling": self._scaling.data[indices].clone(),
            "rotation": self._rotation.data[indices].clone(),
            "group_id": self.geometry_group_id[indices].clone(),
            "is_cluster": self.geometry_is_cluster[indices].clone(),
            "rr_group_id": self.rr_group_id[indices].clone(),
            "rr_is_representative": self.rr_is_representative[indices].clone(),
            "compression_state_id": self.compression_state_id[indices].clone(),
            "grad": self.xyz_gradient_accum[indices].clone(),
            "denom": self.denom[indices].clone(),
            "radii": self.max_radii2D[indices].clone(),
            "optimizer": [],
        }
        if self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                parameter = param_group["params"][0]
                state = self.optimizer.state.get(parameter)
                copied = {}
                if state is not None:
                    for name in ("exp_avg", "exp_avg_sq"):
                        value = state.get(name)
                        if value is not None and value.shape[0] == self.get_xyz.shape[0]:
                            copied[name] = value[indices].clone()
                snapshot["optimizer"].append((parameter, copied))
        return snapshot

    def restore_points(self, snapshot):
        indices = snapshot["indices"]
        with torch.no_grad():
            self._xyz.data[indices] = snapshot["xyz"]
            self._features_dc.data[indices] = snapshot["f_dc"]
            self._features_rest.data[indices] = snapshot["f_rest"]
            self._opacity.data[indices] = snapshot["opacity"]
            self._scaling.data[indices] = snapshot["scaling"]
            self._rotation.data[indices] = snapshot["rotation"]
            self.geometry_group_id[indices] = snapshot["group_id"]
            self.geometry_is_cluster[indices] = snapshot["is_cluster"]
            self.rr_group_id[indices] = snapshot["rr_group_id"]
            self.rr_is_representative[indices] = snapshot["rr_is_representative"]
            self.compression_state_id[indices] = snapshot["compression_state_id"]
            self.xyz_gradient_accum[indices] = snapshot["grad"]
            self.denom[indices] = snapshot["denom"]
            self.max_radii2D[indices] = snapshot["radii"]
            if self.optimizer is not None:
                for parameter, copied in snapshot["optimizer"]:
                    state = self.optimizer.state.get(parameter)
                    if state is None:
                        continue
                    for name, value in copied.items():
                        state[name][indices] = value
        self._validate_geometry_groups()

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(
        self, new_xyz, new_features_dc, new_features_rest, new_opacities,
        new_scaling, new_rotation, new_tmp_radii,
        new_geometry_group_id, new_geometry_is_cluster, new_compression_state_id,
    ):
        self.rr_layout_active = False
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.tmp_radii = torch.cat((self.tmp_radii, new_tmp_radii))
        self.geometry_group_id = torch.cat((self.geometry_group_id, new_geometry_group_id))
        self.geometry_is_cluster = torch.cat((self.geometry_is_cluster, new_geometry_is_cluster))
        self.rr_group_id = torch.cat((self.rr_group_id, new_geometry_group_id.to(torch.int32)))
        self.rr_is_representative = torch.cat((
            self.rr_is_representative,
            torch.zeros_like(new_geometry_is_cluster, dtype=torch.bool),
        ))
        self.compression_state_id = torch.cat((
            self.compression_state_id, new_compression_state_id.long()
        ))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self._validate_geometry_groups()

    def densify_and_split(
        self, grads, grad_threshold, scene_extent, N=2,
        vcd_mask=None, policy_mask=None,
    ):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        # After clone, only the original N points may split; pad so new clones stay False.
        if vcd_mask is not None:
            padded_vcd = torch.zeros((n_init_points,), device="cuda", dtype=torch.bool)
            padded_vcd[:vcd_mask.shape[0]] = vcd_mask
            selected_pts_mask = torch.logical_and(selected_pts_mask, padded_vcd)
        if policy_mask is not None:
            padded_policy = torch.zeros((n_init_points,), device="cuda", dtype=torch.bool)
            padded_policy[:policy_mask.shape[0]] = policy_mask
            selected_pts_mask = torch.logical_and(selected_pts_mask, padded_policy)

        n_split = int(selected_pts_mask.sum().item())
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_tmp_radii = self.tmp_radii[selected_pts_mask].repeat(N)
        n_new = n_split * N
        new_geometry_group_id = self.geometry_group_id[selected_pts_mask].repeat(N)
        new_geometry_is_cluster = self.geometry_is_cluster[selected_pts_mask].repeat(N)
        new_compression_state_id = self.compression_state_id[selected_pts_mask].repeat(N)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_tmp_radii,
            new_geometry_group_id, new_geometry_is_cluster,
            new_compression_state_id,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(n_new, device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        return n_split

    def densify_and_clone(
        self, grads, grad_threshold, scene_extent,
        vcd_mask=None, policy_mask=None,
    ):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        if vcd_mask is not None:
            selected_pts_mask = torch.logical_and(selected_pts_mask, vcd_mask)
        if policy_mask is not None:
            selected_pts_mask = torch.logical_and(selected_pts_mask, policy_mask)

        n_clone = int(selected_pts_mask.sum().item())
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        new_tmp_radii = self.tmp_radii[selected_pts_mask]
        new_geometry_group_id = self.geometry_group_id[selected_pts_mask]
        new_geometry_is_cluster = self.geometry_is_cluster[selected_pts_mask]
        new_compression_state_id = self.compression_state_id[selected_pts_mask]

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacities,
            new_scaling, new_rotation, new_tmp_radii,
            new_geometry_group_id, new_geometry_is_cluster,
            new_compression_state_id,
        )
        return n_clone

    def densify_and_prune(
        self, max_grad, min_opacity, extent, max_screen_size, radii,
        vcd_score=None, vcd_tau_d=5.0, policy_mask=None,
    ):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        vcd_mask = None
        stats = {"n_selected": 0, "n_clone": 0, "n_split": 0, "s_d_median": None, "s_d_max": None}
        if vcd_score is not None:
            vcd_score = vcd_score.reshape(-1)
            n_pts = int(grads.shape[0])
            if int(vcd_score.shape[0]) != n_pts:
                raise ValueError(
                    f"vcd_score length {int(vcd_score.shape[0])} != N={n_pts}"
                )
            vcd_mask = vcd_score > vcd_tau_d
            stats["s_d_median"] = float(vcd_score.median().item())
            stats["s_d_max"] = float(vcd_score.max().item())
        if policy_mask is not None:
            policy_mask = policy_mask.reshape(-1).to(device=grads.device, dtype=torch.bool)
            if int(policy_mask.shape[0]) != int(grads.shape[0]):
                raise ValueError(
                    f"policy_mask length {int(policy_mask.shape[0])} != N={int(grads.shape[0])}"
                )

        self.tmp_radii = radii
        n_clone = self.densify_and_clone(
            grads, max_grad, extent, vcd_mask=vcd_mask, policy_mask=policy_mask
        )
        n_split = self.densify_and_split(
            grads, max_grad, extent, vcd_mask=vcd_mask, policy_mask=policy_mask
        )
        stats["n_clone"] = n_clone
        stats["n_split"] = n_split
        stats["n_selected"] = n_clone + n_split

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
        self.prune_points(prune_mask)
        self._validate_geometry_groups()
        self.tmp_radii = None

        torch.cuda.empty_cache()
        return stats

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
