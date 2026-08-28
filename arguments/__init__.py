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

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._depths = ""
        self._resolution = -1
        self._white_background = False
        self.train_test_exp = False
        self.data_device = "cuda"
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.antialiasing = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.025
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.exposure_lr_init = 0.01
        self.exposure_lr_final = 0.001
        self.exposure_lr_delay_steps = 0
        self.exposure_lr_delay_mult = 0.0
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        # Three-axis densification: VCD recall + DBSCAN structure + SPS budget.
        self.vcd_k = 10
        self.vcd_tau = 0.1
        self.vcd_tau_d = 0.1
        self.depth_l1_weight_init = 1.0
        self.depth_l1_weight_final = 0.01
        self.random_background = False
        self.optimizer_type = "default"
        # Full-cloud DBSCAN geometry grouping.
        self.grouping_config = ""
        self.eps_s_mode = "knn_median"
        self.eps_spatial = 0.0
        self.eps_s_knn = 4
        self.eps_s_multiplier = 4.0
        self.eps_direction = 0.2
        self.eps_color = 0.15
        self.eps_log_scale = 0.45
        self.eps_anisotropy = 0.35
        self.min_samples = 8
        self.compute_cluster_stats = True
        self.structure_group_min_size = 8
        self.structure_group_max_size = 256
        self.visibility_jaccard = 0.20
        self.visibility_group_views = 8
        # SPS contribution score used by the three-axis policy.
        self.sps_gradient_views = 8
        self.sps_lambda_spatial = 0.5
        self.sps_lambda_frequency = 0.5
        self.sps_gamma_frequency = 2.0
        self.three_axis_densify = False
        self.geometry_group_interval = 3000
        self.three_axis_start_iter = 3000
        self.three_axis_interval = 1000
        self.three_axis_sps_views = 2
        self.three_axis_low_sps_quantile = 0.30
        self.three_axis_low_sps_fraction = 0.70
        self.three_axis_budget_ratio = 0.25
        self.three_axis_budget_min = 1
        self.three_axis_budget_max = 4
        # Four-state structure optimization: local error x replaceable redundancy.
        self.four_state_structure = False
        self.state_ema_decay = 0.70
        self.state_error_quantile = 0.70
        self.state_redundancy_ratio = 0.30
        self.state_stability_events = 2
        self.redundancy_log_scale_threshold = 0.25
        self.redundancy_color_threshold = 0.10
        self.redundancy_rotation_threshold = 0.10
        self.redundancy_spatial_scale = 1.0
        self.counterfactual_views = 4
        self.counterfactual_mean_tolerance = 0.001
        self.counterfactual_view_tolerance = 0.005
        self.counterfactual_max_candidates = 256
        self.four_state_recycle_per_group = 1
        self.four_state_prune_ratio = 0.001
        # Representative--Residual quantization-aware rate--distortion training.
        self.rr_qat = False
        self.rr_codec = "rrgs3"
        self.rr_preset = "quality"
        self.rr_qat_from_iter = 15_001
        self.rr_rate_from_iter = 20_001
        self.rr_lambda_rate = 1e-5
        self.rr_rate_warmup = 2_000
        self.rr_xyz_absolute_bits = 20
        self.rr_xyz_residual_step = 2.0 ** -14
        self.rr_scale_step = 1e-4
        self.rr_rotation_step = 1e-5
        self.rr_opacity_step = 1e-4
        self.rr_feature_step = 1e-4
        self.rr_codec_group_min_size = 8
        self.rr_codec_group_max_size = 32
        self.rr_rate_header_bytes = 2048
        self.rr_rate_sample_size = 65536
        self.rr_context_lr = 1e-3
        self.rr_vq_codebook_size = 256
        self.rr_vq_loss_weight = 1.0
        # RRGS3 uses separate QAT, rate, and mask phases.  The hard proxy is
        # blended in first, entropy pressure follows, and destructive masks
        # remain frozen until the rate warmup has completed.
        self.rr_qat_warmup = 1_000
        self.rr_mask_from_iter = 22_001
        self.rr_v3_rate_weight = 1.0
        self.rr_qat_max_initial_psnr_drop = 1.0
        self.rr_entropy_assignment_from_iter = 20_001
        self.rr_geometry_codebook_size = 8192
        self.rr_sh_codebook_size = 4096
        self.rr_vq_patch_size = 16_384
        self.rr_vq_kmeans_iters = 3
        self.rr_vq_init_sample_size = 65_536
        self.rr_vq_commitment_weight = 0.25
        self.rr_vq_codebook_lr = 2e-4
        self.rr_vq_logits_lr = 2e-3
        self.rr_vq_xyz_lmbda = 256.0
        self.rr_vq_scale_lmbda = 32768.0
        self.rr_vq_rotation_lmbda = 256.0
        self.rr_vq_dc_lmbda = 256.0
        self.rr_vq_sh1_lmbda = 256.0
        self.rr_vq_sh2_lmbda = 256.0
        self.rr_vq_sh3_lmbda = 256.0
        self.rr_gs_mask_lambda = 5e-4
        self.rr_sh_mask_lambda = 5e-3
        self.rr_gs_mask_lr = 1e-2
        self.rr_sh_mask_lr = 5e-2
        self.rr_group_mask_lambda = 1e-4
        self.rr_group_mask_lr = 1e-2
        self.rr_mask_threshold = 0.1
        self.rr_reactivate_codeword_period = 1000
        self.rr_reselect_start_iter = 18_000
        self.rr_reselect_end_iter = 27_000
        self.rr_reselect_interval = 3_000
        self.rr_reselect_margin = 0.01
        self.rr_reselect_views = 4
        self.rr_reselect_mean_tolerance = 0.001
        self.rr_reselect_view_tolerance = 0.005
        self.skip_codec = False
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
