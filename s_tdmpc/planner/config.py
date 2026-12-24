"""Configuration for planner-consistent State-Anchored TD-MPC2."""

from __future__ import annotations

from typing import Any

from core.config import apply_state_anchored_defaults


DEFAULTS = {
	"train_iteration": 6,
	"eval_iteration": 6,
	"train_num_samples": 512,
	"eval_num_samples": 512,
	"exploration_noise_scale": 1.0,
	"no_terminal_policy": False,
	"deterministic_terminal_policy": False,
	"planner_backup_h": 0,
	"planner_bc_coef": 0.0,
	"planner_bc_max_age": None,
	"planner_policy_mode": "legacy",
	"planner_policy_kl_coef": 1.0,
	"planner_policy_entropy_coef": 1e-4,
	"planner_policy_max_age": 100000,
	"planner_policy_log_std_min": -3.0,
	"planner_policy_log_std_max": 0.693147,
	"planner_target_max_age": None,
	"td_target_noise": 0.0,
	"planner_diagnostics_interval": 100,
	"planner_diagnostics_ema": 0.05,
	"eval_policy_only": True,
	"eval_reward_err": False,
	"reanalyze_start_update": None,
	"reanalyze_interval": 10,
	"reanalyze_batch_size": 20,
	"reanalyze_alpha": 1.0,
	"reanalyze_beta": 0.0,
	"reanalyze_grad_normalize": False,
	"reanalyze_warm_start": True,
	"random_reanalyze": False,
}


def _has_field(cfg: Any, name: str) -> bool:
	try:
		return name in cfg
	except TypeError:
		return hasattr(cfg, name)


def _set_field(cfg: Any, name: str, value: Any) -> None:
	try:
		setattr(cfg, name, value)
	except (AttributeError, TypeError):
		cfg[name] = value


def apply_planner_consistent_defaults(cfg: Any) -> Any:
	"""Apply and validate defaults for the independent planner variant."""
	cfg = apply_state_anchored_defaults(cfg)
	for name, value in DEFAULTS.items():
		if not _has_field(cfg, name):
			_set_field(cfg, name, value)
	# OnlineTrainer performs exactly ``seed_steps`` pretraining updates. Update
	# versions are one-based, so seed_steps + 1 is the first online update.
	seed_steps = cfg.get("seed_steps", None) if hasattr(cfg, "get") else getattr(
		cfg, "seed_steps", None
	)
	if (
		cfg.reanalyze_start_update is None
		and isinstance(seed_steps, int)
		and not isinstance(seed_steps, bool)
	):
		_set_field(cfg, "reanalyze_start_update", int(seed_steps) + 1)

	if (
		isinstance(cfg.planner_backup_h, bool)
		or not isinstance(cfg.planner_backup_h, int)
		or not 0 <= cfg.planner_backup_h <= cfg.horizon
	):
		raise ValueError(
			"planner_backup_h must be an integer between 0 and horizon."
		)
	for name in ("train_iteration", "eval_iteration"):
		value = getattr(cfg, name)
		if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
			raise ValueError(f"{name} must be a positive integer.")
	for name in ("train_num_samples", "eval_num_samples"):
		value = getattr(cfg, name)
		if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
			raise ValueError(f"{name} must be a positive integer.")
		if value < cfg.num_elites:
			raise ValueError(f"{name} must be at least num_elites.")
		if value < cfg.num_pi_trajs:
			raise ValueError(f"{name} must be at least num_pi_trajs.")
	if not isinstance(cfg.no_terminal_policy, bool):
		raise ValueError("no_terminal_policy must be a boolean.")
	if not isinstance(cfg.deterministic_terminal_policy, bool):
		raise ValueError("deterministic_terminal_policy must be a boolean.")
	if cfg.exploration_noise_scale < 0:
		raise ValueError("exploration_noise_scale must be non-negative.")
	if cfg.planner_bc_coef < 0:
		raise ValueError("planner_bc_coef must be non-negative.")
	if cfg.planner_bc_max_age is not None and cfg.planner_bc_max_age < 0:
		raise ValueError("planner_bc_max_age must be null or non-negative.")
	if cfg.planner_policy_mode not in {"legacy", "mppi_kl"}:
		raise ValueError("planner_policy_mode must be 'legacy' or 'mppi_kl'.")
	if cfg.planner_policy_kl_coef < 0:
		raise ValueError("planner_policy_kl_coef must be non-negative.")
	if cfg.planner_policy_entropy_coef < 0:
		raise ValueError("planner_policy_entropy_coef must be non-negative.")
	if (
		cfg.planner_policy_max_age is not None
		and cfg.planner_policy_max_age < 0
	):
		raise ValueError(
			"planner_policy_max_age must be null or non-negative."
		)
	if cfg.planner_policy_log_std_min >= cfg.planner_policy_log_std_max:
		raise ValueError(
			"planner_policy_log_std_min must be below planner_policy_log_std_max."
		)
	if cfg.planner_policy_mode == "mppi_kl" and cfg.planner_bc_coef != 0:
		raise ValueError(
			"planner_bc_coef must be zero when planner_policy_mode='mppi_kl'."
		)
	if cfg.planner_target_max_age is not None and cfg.planner_target_max_age < 0:
		raise ValueError("planner_target_max_age must be null or non-negative.")
	if cfg.td_target_noise < 0:
		raise ValueError("td_target_noise must be non-negative.")
	if (
		isinstance(cfg.planner_diagnostics_interval, bool)
		or not isinstance(cfg.planner_diagnostics_interval, int)
		or cfg.planner_diagnostics_interval <= 0
	):
		raise ValueError("planner_diagnostics_interval must be a positive integer.")
	if not 0 < cfg.planner_diagnostics_ema <= 1:
		raise ValueError("planner_diagnostics_ema must be in (0, 1].")
	if not isinstance(cfg.eval_policy_only, bool):
		raise ValueError("eval_policy_only must be a boolean.")
	if not isinstance(cfg.eval_reward_err, bool):
		raise ValueError("eval_reward_err must be a boolean.")
	if (
		cfg.reanalyze_start_update is not None
		and (
			isinstance(cfg.reanalyze_start_update, bool)
			or not isinstance(cfg.reanalyze_start_update, int)
			or cfg.reanalyze_start_update < 0
		)
	):
		raise ValueError(
			"reanalyze_start_update must be null or a non-negative integer."
		)
	if cfg.reanalyze_interval < 0:
		raise ValueError("reanalyze_interval must be non-negative.")
	if cfg.reanalyze_batch_size < 0:
		raise ValueError("reanalyze_batch_size must be non-negative.")
	if cfg.reanalyze_alpha < 0 or cfg.reanalyze_beta < 0:
		raise ValueError("reanalyze_alpha and reanalyze_beta must be non-negative.")
	if not isinstance(cfg.reanalyze_grad_normalize, bool):
		raise ValueError("reanalyze_grad_normalize must be a boolean.")
	if not isinstance(cfg.reanalyze_warm_start, bool):
		raise ValueError("reanalyze_warm_start must be a boolean.")
	if not isinstance(cfg.random_reanalyze, bool):
		raise ValueError("random_reanalyze must be a boolean.")
	return cfg
