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
        self.spatial_group_id = torch.empty(0, dtype=torch.int32)
        self.spatial_is_cluster = torch.empty(0, dtype=torch.bool)
        # Frozen Representative--Residual layout used by QAT and the final codec.
        self.compression_group_id = torch.empty(0, dtype=torch.int32)
        self.compression_is_representative = torch.empty(0, dtype=torch.bool)
        self.compression_layout_active = False
        # Compression state is retained in the checkpoint/PLY schema used by
        # the four final experiments.
        self.compression_state_id = torch.empty(0, dtype=torch.int64)
        self._compression_proxy = None
        self.compression_rate_stats = {}
        self.appearance_model = None
        self.appearance_aux_loss = torch.tensor(0.0)
        self.setup_functions()

    def capture(self):
        """Return the named, versioned end-to-end training state."""
        return {
            "format": "compressed_gaussian_training_state",
            "version": 1,
            "model": {
                "active_sh_degree": self.active_sh_degree,
                "xyz": self._xyz,
                "features_dc": self._features_dc,
                "features_rest": self._features_rest,
                "scaling": self._scaling,
                "rotation": self._rotation,
                "opacity": self._opacity,
                "max_radii2D": self.max_radii2D,
                "xyz_gradient_accum": self.xyz_gradient_accum,
                "denom": self.denom,
                "spatial_lr_scale": self.spatial_lr_scale,
            },
            "densification": {
                "group_id": self.spatial_group_id,
                "is_cluster": self.spatial_is_cluster,
            },
            "compression": {
                "group_id": self.compression_group_id,
                "is_representative": self.compression_is_representative,
                "layout_active": self.compression_layout_active,
                "state_id": self.compression_state_id,
                "appearance_state": (
                    None if self.appearance_model is None
                    else self.appearance_model.export_state()
                ),
            },
            "optimizer": self.optimizer.state_dict(),
        }
    
    def restore(self, state, training_args):
        if not isinstance(state, dict) or state.get("format") != "compressed_gaussian_training_state":
            raise ValueError("checkpoint is not a compressed Gaussian training state")
        if state.get("version") != 1:
            raise ValueError("unsupported compressed Gaussian training-state version")
        model = state["model"]
        self.active_sh_degree = model["active_sh_degree"]
        self._xyz = model["xyz"]
        self._features_dc = model["features_dc"]
        self._features_rest = model["features_rest"]
        self._scaling = model["scaling"]
        self._rotation = model["rotation"]
        self._opacity = model["opacity"]
        self.max_radii2D = model["max_radii2D"]
        self.spatial_lr_scale = model["spatial_lr_scale"]
        densification = state["densification"]
        self.spatial_group_id = densification["group_id"].to(torch.int32)
        self.spatial_is_cluster = densification["is_cluster"].bool()
        compression = state["compression"]
        self.compression_group_id = compression["group_id"].to(torch.int32)
        self.compression_is_representative = compression["is_representative"].bool()
        self.compression_layout_active = bool(compression["layout_active"])
        self.compression_state_id = compression["state_id"].long()
        appearance_state = compression.get("appearance_state")
        if appearance_state is not None:
            appearance_state = dict(appearance_state)
            appearance_state["rate_sample_size"] = int(
                getattr(training_args, "compression_rate_sample_size", 16384)
            )
            from compression.causal_sh_residuals import CausalSHResidualQAT
            self.appearance_model = CausalSHResidualQAT.from_state(
                appearance_state, self._xyz.device
            ).to(self._xyz.device)
        self._validate_spatial_groups()
        self.training_setup(training_args)
        self.xyz_gradient_accum = model["xyz_gradient_accum"]
        self.denom = model["denom"]
        self.optimizer.load_state_dict(state["optimizer"])

    @property
    def get_scaling(self):
        if self._compression_proxy is not None:
            return self._compression_proxy["scaling"]
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        if self._compression_proxy is not None:
            return self._compression_proxy["rotation"]
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        if self._compression_proxy is not None:
            return self._compression_proxy["xyz"]
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self.get_features_dc
        features_rest = self.get_features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_features_dc(self):
        if self._compression_proxy is not None:
            return self._compression_proxy["features_dc"]
        return self._features_dc
    
    @property
    def get_features_rest(self):
        if self._compression_proxy is not None:
            return self._compression_proxy["features_rest"]
        return self._features_rest
    
    @property
    def get_opacity(self):
        raw = self._opacity
        if self._compression_proxy is not None:
            raw = self._compression_proxy["opacity_raw"]
            if "opacity_gate" in self._compression_proxy:
                return self.opacity_activation(raw) * self._compression_proxy["opacity_gate"]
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

        self.spatial_group_id = torch.arange(
            self.get_xyz.shape[0], dtype=torch.int32, device="cuda"
        )
        self.spatial_is_cluster = torch.zeros(
            self.get_xyz.shape[0], dtype=torch.bool, device="cuda"
        )
        self.compression_group_id = torch.arange(
            self.get_xyz.shape[0], dtype=torch.int32, device="cuda"
        )
        self.compression_is_representative = torch.ones(
            self.get_xyz.shape[0], dtype=torch.bool, device="cuda"
        )
        self.compression_layout_active = False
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

    def update_spatial_groups(self, config=None):
        """Refresh the full-cloud DBSCAN geometry assignment."""
        from densification.spatial_grouping import build_spatial_groups
        with torch.no_grad():
            inputs = self._grouping_inputs()
            geometry = build_spatial_groups(
                inputs[0], inputs[1], inputs[2], inputs[3], config=config,
            )
            self.spatial_group_id = geometry.spatial_group_id
            self.spatial_is_cluster = geometry.spatial_is_cluster
            self._validate_spatial_groups()
        return geometry.stats

    def _validate_spatial_groups(self):
        n_points = int(self._xyz.shape[0])
        if int(self.spatial_group_id.shape[0]) != n_points:
            raise RuntimeError("spatial_group_id length does not match Gaussian count")
        if int(self.spatial_is_cluster.shape[0]) != n_points:
            raise RuntimeError("spatial_is_cluster length does not match Gaussian count")
        if n_points > 0 and bool((self.spatial_group_id < 0).any()):
            raise RuntimeError("spatial_group_id must cover every Gaussian")
        if int(self.compression_group_id.shape[0]) != n_points:
            raise RuntimeError("compression_group_id length does not match Gaussian count")
        if int(self.compression_is_representative.shape[0]) != n_points:
            raise RuntimeError("compression_is_representative length does not match Gaussian count")
        if int(self.compression_state_id.shape[0]) != n_points:
            raise RuntimeError("compression_state_id length does not match Gaussian count")

    def has_compression_layout(self):
        if not self.compression_layout_active:
            return False
        n = int(self._xyz.shape[0])
        if n == 0 or int(self.compression_group_id.shape[0]) != n:
            return False
        groups = torch.unique(self.compression_group_id)
        if not bool(groups.numel()) or not torch.equal(
            groups.long(), torch.arange(groups.numel(), device=groups.device)
        ):
            return False
        representative_counts = torch.bincount(
            self.compression_group_id[self.compression_is_representative].long(),
            minlength=int(groups.numel()),
        )
        return bool((representative_counts == 1).all())

    def build_compression_layout(self, min_size=8, max_size=32):
        """Freeze the exact codec groups and representatives for QAT."""
        from compression.scene_io import build_codec_groups, robust_representative
        with torch.no_grad():
            xyz = self._xyz.detach().cpu().numpy()
            scale = self._scaling.detach().cpu().numpy()
            rotation = self.rotation_activation(self._rotation).detach().cpu().numpy()
            dc = self._features_dc[:, 0, :].detach().cpu().numpy()
            groups = build_codec_groups(
                xyz,
                self.spatial_group_id.detach().cpu().numpy(),
                self.spatial_is_cluster.detach().cpu().numpy(),
                min_size,
                max_size,
            )
            compression_group_id_np = np.empty(len(xyz), dtype=np.int32)
            compression_is_representative_np = np.zeros(len(xyz), dtype=np.bool_)
            for group_number, members in enumerate(groups):
                compression_group_id_np[members] = group_number
                representative = robust_representative(
                    members, xyz, scale, rotation, dc
                )
                compression_is_representative_np[representative] = True
            self.compression_group_id = torch.from_numpy(compression_group_id_np).to(self._xyz.device)
            self.compression_is_representative = torch.from_numpy(
                compression_is_representative_np
            ).to(self._xyz.device)
            self.compression_layout_active = True
        self._validate_spatial_groups()
        return {
            "n_groups": len(groups),
            "n_representatives": int(compression_is_representative_np.sum()),
        }

    def initialize_causal_sh_residuals(
        self, codebook_size=256, rate_sample_size=16384,
    ):
        """Freeze causal geometry order and initialize causal SH residual VQ."""
        from compression.causal_geometry_residuals import (
            GeometryResidualConfig, build_geometry_state,
            geometry_parent_tables,
        )
        from compression.causal_sh_residuals import CausalSHResidualQAT, SHResidualConfig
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
                "group_id": self.spatial_group_id.detach().cpu().numpy(),
                "is_cluster": self.spatial_is_cluster.detach().cpu().numpy(),
            }
            geometry_state = build_geometry_state(
                model, GeometryResidualConfig()
            )
            parent_original, kinds_original = geometry_parent_tables(
                geometry_state, len(model["xyz"])
            )
            parents = torch.from_numpy(parent_original).to(self._xyz.device)
            kinds = torch.from_numpy(kinds_original).to(self._xyz.device)
        appearance_config = SHResidualConfig(
            codebook_size=codebook_size, rate_sample_size=rate_sample_size,
        )
        self.appearance_model = CausalSHResidualQAT.initialize(
            self._features_rest, parents, kinds, appearance_config,
            geometry_state=geometry_state,
        ).to(self._xyz.device)
        return {
            "n_roots": int((kinds == 0).sum().item()),
            "n_representatives": int((kinds <= 1).sum().item()),
            "sh_rank": self.appearance_model.rank,
            "rvq_stages": self.appearance_model.stages,
            "appearance_backend": "causal_sh_residuals",
            "geometry_backend": geometry_state["format"],
            "geometry_member_order": geometry_state["member_order"],
            "geometry_xyz_step": geometry_state["xyz_step"],
            "geometry_scale_step": geometry_state["scale_step"],
        }

    def attach_appearance_optimizer(self, learning_rate):
        if self.appearance_model is None or self.optimizer is None:
            return
        expected = list(self.appearance_model.parameters())
        existing = [
            group for group in self.optimizer.param_groups
            if group.get("name") == "appearance_residuals"
        ]
        if existing:
            if len(existing) != 1 or [id(value) for value in existing[0]["params"]] != [
                id(value) for value in expected
            ]:
                raise RuntimeError(
                    "restored appearance optimizer group does not reference the active model"
                )
            return
        self.optimizer.add_param_group({
            "params": expected,
            "lr": float(learning_rate),
            "name": "appearance_residuals",
        })

    def enable_compression_proxy(
        self, config, estimate_rate=True, quantization_strength=1.0,
        update_index=True,
    ):
        if self.appearance_model is None:
            raise RuntimeError("causal SH residual state is not initialized")
        from compression.quantization import build_attribute_proxy
        proxy, rate_stats = build_attribute_proxy(
            self._xyz, self._scaling, self._rotation,
            self._features_dc, self._features_rest, self._opacity,
            self.appearance_model.parents, self.appearance_model.kinds, config,
            estimate_rate=estimate_rate,
        )
        strength = float(quantization_strength)
        proxy["rotation"] = torch.nn.functional.normalize(
            self.rotation_activation(self._rotation)
            + strength * (
                proxy["rotation"] - self.rotation_activation(self._rotation)
            ), dim=-1,
        )
        proxy["features_dc"] = self._features_dc + strength * (
            proxy["features_dc"] - self._features_dc
        )
        proxy["opacity_raw"] = self._opacity + strength * (
            proxy["opacity_raw"] - self._opacity
        )
        geometry_state = self.appearance_model.geometry_state
        if geometry_state is not None:
            from compression.causal_geometry_residuals import build_geometry_proxy
            geometry_proxy, causal_rate = build_geometry_proxy(
                self._xyz, self._scaling, geometry_state,
                strength=strength, estimate_rate=estimate_rate,
                rate_sample_size=config.rate_sample_size,
            )
            proxy.update(geometry_proxy)
            obsolete = (
                "root_xyz", "child_xyz", "root_scale", "child_scale"
            )
            removed = sum(
                rate_stats["streams"].get(name, self._xyz.new_zeros(()))
                for name in obsolete
            )
            for name in obsolete:
                rate_stats["streams"].pop(name, None)
            rate_stats["streams"].update(causal_rate["streams"])
            rate_stats["bits"] = rate_stats["bits"] - removed + causal_rate["bits"]
            rate_stats["geometry_bits"] = (
                rate_stats["geometry_bits"] - removed + causal_rate["bits"]
            )
        self._compression_proxy = proxy
        appearance = self.appearance_model(
            self._features_rest, estimate_rate=estimate_rate,
            quantization_strength=strength,
            update_index=update_index,
        )
        scalar_rest_bits = rate_stats["streams"]["features_rest"]
        active_fraction = appearance["active_probability"].mean()
        header_bits = rate_stats["constant_bits"]
        scalar_variable_bits = (
            rate_stats["bits"] - rate_stats["constant_bits"] - scalar_rest_bits
        )
        appearance_bits = (
            appearance["rate_bits"] + appearance["stage_count_bits"]
            + appearance["fixed_side_bits"]
        )
        total_bits = header_bits + active_fraction * scalar_variable_bits + appearance_bits
        rate_stats["bits"] = total_bits
        rate_stats["bits_per_gaussian"] = total_bits / float(self._xyz.shape[0])
        rate_stats["geometry_bits"] = active_fraction * rate_stats["geometry_bits"]
        rate_stats["appearance_bits"] = (
            active_fraction * (rate_stats["appearance_bits"] - scalar_rest_bits)
            + appearance_bits
        )
        rate_stats["constant_bits"] = (
            rate_stats["constant_bits"] + appearance["fixed_side_bits"]
        )
        rate_stats["streams"]["features_rest"] = appearance_bits
        rate_stats["streams"]["rvq_indices"] = (
            appearance["rate_bits"]
        )
        rate_stats["streams"]["rvq_stage_counts"] = appearance["stage_count_bits"]
        rate_stats["streams"]["appearance_side_information"] = appearance["fixed_side_bits"]
        self._compression_proxy["features_rest"] = appearance["features_rest"]
        self._compression_proxy["opacity_gate"] = appearance["keep_gate"].unsqueeze(1)
        self.appearance_aux_loss = appearance["commitment_loss"]
        self.compression_rate_stats = rate_stats
        return rate_stats

    def save_compression_state(self, model_path):
        if self.appearance_model is None:
            return None
        output = os.path.join(model_path, "compression_state.pt")
        torch.save(self.appearance_model.export_state(), output)
        return output

    def clear_compression_proxy(self):
        self._compression_proxy = None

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

        if self.appearance_model is not None:
            self.optimizer.add_param_group({
                "params": list(self.appearance_model.parameters()),
                "lr": float(getattr(training_args, "appearance_context_lr", 1e-3)),
                "name": "appearance_residuals",
            })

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
        l.append('spatial_group_id')
        l.append('spatial_is_cluster')
        l.append('compression_group_id')
        l.append('compression_is_representative')
        l.append('compression_layout_active')
        l.append('compression_state_id')
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        features_rest = self._features_rest.detach()
        f_rest = features_rest.transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        spatial_group_id = self.spatial_group_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        spatial_is_cluster = self.spatial_is_cluster.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        compression_group_id = self.compression_group_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        compression_is_representative = self.compression_is_representative.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        compression_layout_active = np.full((xyz.shape[0], 1), float(self.compression_layout_active), dtype=np.float32)
        compression_state_id = self.compression_state_id.detach().cpu().numpy().astype(np.float32).reshape(-1, 1)
        attributes = np.concatenate((
            xyz, normals, f_dc, f_rest, opacities, scale, rotation,
            spatial_group_id, spatial_is_cluster,
            compression_group_id, compression_is_representative,
            compression_layout_active,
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
        if "spatial_group_id" in names and "spatial_is_cluster" in names:
            spatial_group_id = np.asarray(
                plydata.elements[0]["spatial_group_id"]
            )[..., np.newaxis].astype(np.float32)
            spatial_is_cluster = np.asarray(
                plydata.elements[0]["spatial_is_cluster"]
            )[..., np.newaxis].astype(np.float32)
        else:
            spatial_group_id = np.arange(xyz.shape[0], dtype=np.float32).reshape(-1, 1)
            spatial_is_cluster = np.zeros((xyz.shape[0], 1), dtype=np.float32)
        if "compression_group_id" in names and "compression_is_representative" in names:
            compression_group_id = np.asarray(
                plydata.elements[0]["compression_group_id"]
            )[..., np.newaxis].astype(np.float32)
            compression_is_representative = np.asarray(
                plydata.elements[0]["compression_is_representative"]
            )[..., np.newaxis].astype(np.float32)
            compression_layout_active = (
                "compression_layout_active" in names
                and bool(np.asarray(plydata.elements[0]["compression_layout_active"]).all())
            )
        else:
            compression_group_id = np.arange(xyz.shape[0], dtype=np.float32).reshape(-1, 1)
            compression_is_representative = np.ones((xyz.shape[0], 1), dtype=np.float32)
            compression_layout_active = False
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
        self.spatial_group_id = torch.from_numpy(spatial_group_id).squeeze(-1).to(torch.int32).cuda()
        self.spatial_is_cluster = torch.from_numpy(spatial_is_cluster).squeeze(-1).bool().cuda()
        self.compression_group_id = torch.from_numpy(compression_group_id).squeeze(-1).to(torch.int32).cuda()
        self.compression_is_representative = torch.from_numpy(compression_is_representative).squeeze(-1).bool().cuda()
        self.compression_layout_active = compression_layout_active
        self.compression_state_id = torch.from_numpy(
            compression_state_id
        ).squeeze(-1).long().cuda()
        self._validate_spatial_groups()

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
        self.compression_layout_active = False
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
        self.spatial_group_id = self.spatial_group_id[valid_points_mask]
        self.spatial_is_cluster = self.spatial_is_cluster[valid_points_mask]
        self.compression_group_id = self.compression_group_id[valid_points_mask]
        self.compression_is_representative = self.compression_is_representative[valid_points_mask]
        self.compression_state_id = self.compression_state_id[valid_points_mask]
        self._validate_spatial_groups()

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
        new_spatial_group_id, new_spatial_is_cluster, new_compression_state_id,
    ):
        self.compression_layout_active = False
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
        self.spatial_group_id = torch.cat((self.spatial_group_id, new_spatial_group_id))
        self.spatial_is_cluster = torch.cat((self.spatial_is_cluster, new_spatial_is_cluster))
        self.compression_group_id = torch.cat((self.compression_group_id, new_spatial_group_id.to(torch.int32)))
        self.compression_is_representative = torch.cat((
            self.compression_is_representative,
            torch.zeros_like(new_spatial_is_cluster, dtype=torch.bool),
        ))
        self.compression_state_id = torch.cat((
            self.compression_state_id, new_compression_state_id.long()
        ))
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self._validate_spatial_groups()

    def densify_and_split(
        self, grads, grad_threshold, scene_extent, N=2,
        multiview_mask=None, policy_mask=None,
    ):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)
        # After clone, only the original N points may split; pad so new clones stay False.
        if multiview_mask is not None:
            padded_multiview = torch.zeros((n_init_points,), device="cuda", dtype=torch.bool)
            padded_multiview[:multiview_mask.shape[0]] = multiview_mask
            selected_pts_mask = torch.logical_and(selected_pts_mask, padded_multiview)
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
        new_spatial_group_id = self.spatial_group_id[selected_pts_mask].repeat(N)
        new_spatial_is_cluster = self.spatial_is_cluster[selected_pts_mask].repeat(N)
        new_compression_state_id = self.compression_state_id[selected_pts_mask].repeat(N)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_tmp_radii,
            new_spatial_group_id, new_spatial_is_cluster,
            new_compression_state_id,
        )

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(n_new, device="cuda", dtype=bool)))
        self.prune_points(prune_filter)
        return n_split

    def densify_and_clone(
        self, grads, grad_threshold, scene_extent,
        multiview_mask=None, policy_mask=None,
    ):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
        if multiview_mask is not None:
            selected_pts_mask = torch.logical_and(selected_pts_mask, multiview_mask)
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
        new_spatial_group_id = self.spatial_group_id[selected_pts_mask]
        new_spatial_is_cluster = self.spatial_is_cluster[selected_pts_mask]
        new_compression_state_id = self.compression_state_id[selected_pts_mask]

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacities,
            new_scaling, new_rotation, new_tmp_radii,
            new_spatial_group_id, new_spatial_is_cluster,
            new_compression_state_id,
        )
        return n_clone

    def densify_and_prune(
        self, max_grad, min_opacity, extent, max_screen_size, radii,
        multiview_error_score=None, multiview_error_score_threshold=5.0, policy_mask=None,
    ):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        multiview_mask = None
        stats = {"n_selected": 0, "n_clone": 0, "n_split": 0, "s_d_median": None, "s_d_max": None}
        if multiview_error_score is not None:
            multiview_error_score = multiview_error_score.reshape(-1)
            n_pts = int(grads.shape[0])
            if int(multiview_error_score.shape[0]) != n_pts:
                raise ValueError(
                    f"multiview_error_score length {int(multiview_error_score.shape[0])} != N={n_pts}"
                )
            multiview_mask = multiview_error_score > multiview_error_score_threshold
            stats["s_d_median"] = float(multiview_error_score.median().item())
            stats["s_d_max"] = float(multiview_error_score.max().item())
        if policy_mask is not None:
            policy_mask = policy_mask.reshape(-1).to(device=grads.device, dtype=torch.bool)
            if int(policy_mask.shape[0]) != int(grads.shape[0]):
                raise ValueError(
                    f"policy_mask length {int(policy_mask.shape[0])} != N={int(grads.shape[0])}"
                )

        self.tmp_radii = radii
        n_clone = self.densify_and_clone(
            grads, max_grad, extent, multiview_mask=multiview_mask, policy_mask=policy_mask
        )
        n_split = self.densify_and_split(
            grads, max_grad, extent, multiview_mask=multiview_mask, policy_mask=policy_mask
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
        self._validate_spatial_groups()
        self.tmp_radii = None

        torch.cuda.empty_cache()
        return stats

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
