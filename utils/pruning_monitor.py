"""Reconstruction-aware pruning schedule state."""

import copy
import os


DEFAULT_PRUNING_CONFIG = {
    "rps": {
        "enabled": False,
        "target_ratio": 0.1,
        "beta": 0.95,
        "check_interval": 1000,
        "max_refine_steps": 2000,
        "final_refine_steps": 1000,
        "monitor_views": 0,
    },
    "sps": {
        "lambda_spatial": 0.5,
        "lambda_frequency": 0.5,
        "gamma_frequency": 2.0,
        "gradient_views": 8,
    },
}


def _merge_dict(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge_dict(base[key], value)
        else:
            base[key] = value
    return base


def load_pruning_config(config_path=None):
    config = copy.deepcopy(DEFAULT_PRUNING_CONFIG)
    if not config_path:
        candidate = os.path.join(
            os.path.dirname(__file__), "..", "configs", "pruning_config.yaml"
        )
        config_path = candidate if os.path.isfile(candidate) else None
    if config_path:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to load the pruning configuration"
            ) from exc
        with open(config_path, "r", encoding="utf-8") as handle:
            _merge_dict(config, yaml.safe_load(handle) or {})
    return config


def config_from_args(args):
    config = load_pruning_config(getattr(args, "pruning_config", None) or None)
    rps = config["rps"]
    sps = config["sps"]
    rps.update(
        enabled=bool(getattr(args, "rps_enabled", rps["enabled"])),
        target_ratio=float(getattr(args, "rps_target_ratio", rps["target_ratio"])),
        beta=float(getattr(args, "rps_beta", rps["beta"])),
        check_interval=int(getattr(args, "rps_check_interval", rps["check_interval"])),
        max_refine_steps=int(
            getattr(args, "rps_max_refine_steps", rps["max_refine_steps"])
        ),
        final_refine_steps=int(
            getattr(args, "rps_final_refine_steps", rps["final_refine_steps"])
        ),
        monitor_views=int(getattr(args, "rps_monitor_views", rps["monitor_views"])),
    )
    sps.update(
        gradient_views=int(getattr(args, "sps_gradient_views", sps["gradient_views"])),
        lambda_spatial=float(
            getattr(args, "sps_lambda_spatial", sps["lambda_spatial"])
        ),
        lambda_frequency=float(
            getattr(args, "sps_lambda_frequency", sps["lambda_frequency"])
        ),
        gamma_frequency=float(
            getattr(args, "sps_gamma_frequency", sps["gamma_frequency"])
        ),
    )
    validate_pruning_config(config)
    return config


def validate_pruning_config(config):
    rps = config["rps"]
    sps = config["sps"]
    if not 0.0 < float(rps["target_ratio"]) <= 1.0:
        raise ValueError("rps.target_ratio must be in (0, 1]")
    if not 0.0 < float(rps["beta"]) <= 1.0:
        raise ValueError("rps.beta must be in (0, 1]")
    if int(rps["check_interval"]) <= 0 or int(rps["max_refine_steps"]) <= 0:
        raise ValueError("RPS intervals must be positive")
    if int(rps["monitor_views"]) < 0:
        raise ValueError("rps.monitor_views must be non-negative")
    if int(sps["gradient_views"]) <= 0:
        raise ValueError("sps.gradient_views must be positive")
    if float(sps["lambda_spatial"]) < 0 or float(sps["lambda_frequency"]) < 0:
        raise ValueError("SPS weights must be non-negative")
    if float(sps["lambda_spatial"]) + float(sps["lambda_frequency"]) <= 0:
        raise ValueError("At least one SPS weight must be positive")


class PruningMonitor:
    def __init__(self, config, start_iteration, total_iterations):
        self.config = copy.deepcopy(config)
        rps = config["rps"]
        self.start_iteration = int(start_iteration)
        self.total_iterations = int(total_iterations)
        self.final_prune_iteration = max(
            self.start_iteration,
            self.total_iterations - int(rps["final_refine_steps"]),
        )
        self.beta = float(rps["beta"])
        self.check_interval = int(rps["check_interval"])
        self.max_refine_steps = int(rps["max_refine_steps"])
        self.target_ratio = float(rps["target_ratio"])
        self.n_initial = None
        self.n_target = None
        self.prune_rounds = 0
        self.last_prune_iteration = None
        self.last_post_prune_l1 = None

    def initialize(self, n_initial):
        if self.n_initial is not None:
            return
        self.n_initial = int(n_initial)
        self.n_target = max(1, int(round(self.n_initial * self.target_ratio)))

    @property
    def initialized(self):
        return self.n_initial is not None

    def should_check(self, iteration, current_n):
        if iteration < self.start_iteration or int(current_n) <= int(self.n_target or 0):
            return False
        if iteration > self.final_prune_iteration:
            return False
        return (iteration - self.start_iteration) % self.check_interval == 0

    def should_prune(self, current_l1, iteration):
        if self.prune_rounds == 0:
            return True, "initial"
        if current_l1 <= self.beta * self.last_post_prune_l1:
            return True, "recovered"
        if iteration - self.last_prune_iteration >= self.max_refine_steps:
            return True, "max_refine"
        return False, "refining"

    def next_target(self, current_n, iteration):
        current_n = int(current_n)
        if iteration >= self.final_prune_iteration:
            return self.n_target
        remaining_gap = max(0, current_n - self.n_target)
        return max(self.n_target, current_n - (remaining_gap + 1) // 2)

    def record_prune(self, iteration, post_prune_l1):
        self.prune_rounds += 1
        self.last_prune_iteration = int(iteration)
        self.last_post_prune_l1 = float(post_prune_l1)

    def state_dict(self):
        return {
            "n_initial": self.n_initial,
            "n_target": self.n_target,
            "prune_rounds": self.prune_rounds,
            "last_prune_iteration": self.last_prune_iteration,
            "last_post_prune_l1": self.last_post_prune_l1,
        }

    def load_state_dict(self, state):
        if not state:
            return
        self.n_initial = state.get("n_initial")
        self.n_target = state.get("n_target")
        self.prune_rounds = int(state.get("prune_rounds", 0))
        self.last_prune_iteration = state.get("last_prune_iteration")
        self.last_post_prune_l1 = state.get("last_post_prune_l1")
