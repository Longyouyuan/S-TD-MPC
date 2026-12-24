"""Planner-consistent State-Anchored TD-MPC2 agent."""

from __future__ import annotations

from time import perf_counter

import torch
import torch.nn.functional as F

from common import math
from common.scale import RunningScale
from core.agent import StateAnchoredTDMPC2
from planner.config import apply_planner_consistent_defaults


class PlannerConsistentStateAnchoredTDMPC2(StateAnchoredTDMPC2):
	"""SA-TD-MPC2 with cached planner targets and lazy MPC reanalysis."""

	_PLANNER_CHECKPOINT_VERSION = 1
	_REANALYSIS_EMA_NAMES = (
		"reanalyze_wall_ms",
		"cached_vs_refreshed_first_action_l2",
		"cached_vs_refreshed_mean_l2",
		"reanalyze_cached_std_mean",
		"reanalyze_refreshed_std_mean",
		"reanalyze_cached_min_std_frac",
		"reanalyze_refreshed_min_std_frac",
	)
	_PLANNER_VALUE_EMA_NAMES = (
		"planner_q_mpc_minus_pi",
		"planner_td_mpc_minus_pi",
		"planner_td_mpc_pi_abs_diff",
	)

	def __init__(self, cfg):
		cfg = apply_planner_consistent_defaults(cfg)
		configured_base_iterations = cfg.iterations
		if cfg.reanalyze_start_update is None:
			# Direct agent fixtures may not have an environment-derived seed_steps.
			# With zero seed updates, version 1 is the first post-seed update.
			cfg.reanalyze_start_update = 1
		super().__init__(cfg)
		self.cfg = cfg
		# StateAnchoredTDMPC2 retains TD-MPC2's +2-iteration heuristic for
		# action spaces with at least 20 dimensions. Apply the same bonus to both
		# new configured iteration counts so their defaults exactly reproduce the
		# old planner behavior (e.g. dog-run: configured 6, effective 8).
		self._planner_iteration_bonus = (
			self.cfg.iterations - configured_base_iterations
		)
		self._train_iterations = (
			self.cfg.train_iteration + self._planner_iteration_bonus
		)
		self._eval_iterations = (
			self.cfg.eval_iteration + self._planner_iteration_bonus
		)
		self._planning_horizon = self.cfg.horizon + int(
			self.cfg.no_terminal_policy
		)
		if self.cfg.no_terminal_policy:
			self._prev_mean = torch.nn.Buffer(torch.zeros(
				self._planning_horizon,
				self.cfg.action_dim,
				device=self.device,
			))
		self.register_buffer(
			"_planner_update_count",
			torch.tensor(0, dtype=torch.long, device=self.device),
		)
		self.register_buffer(
			"_reanalyze_grad_ema",
			torch.tensor(0.0, device=self.device),
		)
		self.register_buffer(
			"_reanalyze_events_total",
			torch.tensor(0, dtype=torch.long, device=self.device),
		)
		self.register_buffer(
			"_reanalyze_labels_total",
			torch.tensor(0, dtype=torch.long, device=self.device),
		)
		self.register_buffer(
			"_reanalyze_ema_updates",
			torch.tensor(0, dtype=torch.long, device=self.device),
		)
		self.register_buffer(
			"_planner_value_ema_updates",
			torch.tensor(0, dtype=torch.long, device=self.device),
		)
		for name in self._REANALYSIS_EMA_NAMES + self._PLANNER_VALUE_EMA_NAMES:
			self.register_buffer(
				f"_{name}_ema", torch.tensor(0.0, device=self.device)
			)
		self._planner_update_count_cpu = 0
		self._last_update_reanalyzed = False
		# Test/diagnostic instrumentation proving the beta=0 fast path never
		# enters action-gradient computation.
		self._q_action_grad_score_calls = 0
		# KL has a different numerical scale than critic values.  Keep its
		# normalizer independent from the legacy actor's Q scale.
		self.planner_policy_scale = RunningScale(self.cfg)

	@property
	def planning_horizon(self) -> int:
		"""Number of optimized actions (H, or H+1 without terminal policy)."""
		return self._planning_horizon

	@property
	def effective_train_iteration(self) -> int:
		return self._train_iterations

	@property
	def effective_eval_iteration(self) -> int:
		return self._eval_iterations

	@property
	def planner_version(self) -> int:
		"""Monotonic model/planner update version used by replay labels."""
		return self._planner_update_count_cpu

	def will_reanalyze_next_update(self) -> bool:
		"""Return whether the next online update is scheduled to refresh replay."""
		version = self._planner_update_count_cpu + 1
		return bool(
			self.cfg.reanalyze_interval > 0
			and self.cfg.reanalyze_batch_size > 0
			and version >= self.cfg.reanalyze_start_update
			and version % self.cfg.reanalyze_interval == 0
		)

	@property
	def reanalysis_plan(self):
		"""Return the lazily compiled batched planner used for replay refreshes."""
		plan = getattr(self, "_reanalysis_plan_val", None)
		if plan is not None:
			return plan
		plan = (
			torch.compile(self._reanalysis_search, mode="reduce-overhead")
			if self.cfg.compile
			else self._reanalysis_search
		)
		self._reanalysis_plan_val = plan
		return plan

	@torch.no_grad()
	def _terminal_planner_q(self, state, action, features):
		"""Evaluate the terminal action using the original planner Q rule."""
		return self.model.Q(
			state,
			action,
			return_type="avg",
			target=False,
			_features=features,
		)

	@torch.no_grad()
	def _planner_terminal_action(self, state, features):
		"""Return the policy action used for the MPC terminal bootstrap."""
		action, info = self.model.pi(state, _features=features)
		if self.cfg.deterministic_terminal_policy:
			return info["mean"]
		return action

	@torch.no_grad()
	def _estimate_planner_value(self, state, actions):
		"""Match the existing SA planner objective for a flattened batch."""
		value, discount = 0, 1
		termination = torch.zeros(
			state.shape[0], 1, dtype=torch.float32, device=state.device
		)
		features = self.model.features(state)
		for t in range(self.cfg.horizon):
			reward = math.two_hot_inv(
				self.model.reward(state, actions[t], _features=features),
				self.cfg,
			)
			state = self.model.next(state, actions[t], _features=features)
			value = value + discount * (1 - termination) * reward
			discount = discount * self.discount
			features = self.model.features(state)
			if self.cfg.episodic:
				termination = torch.clip(
					termination
					+ (
						self.model.termination(state, _features=features) > 0.5
					).float(),
					max=1.0,
				)
		if self.cfg.no_terminal_policy:
			action = actions[self.cfg.horizon]
		else:
			action = self._planner_terminal_action(state, features)
		return value + discount * (1 - termination) * self._terminal_planner_q(
			state, action, features
		)

	@torch.no_grad()
	def _planner_search(
		self,
		obs,
		initial_mean=None,
		initial_std=None,
		*,
		num_samples=None,
		iterations=None,
	):
		"""Run batched MPPI without touching online temporal warm-start state."""
		self.model._assert_single_task(None)
		root = self.model.encode(obs)
		batch_size = root.shape[0]
		num_samples = (
			self.cfg.train_num_samples if num_samples is None else num_samples
		)
		iterations = (
			self._train_iterations if iterations is None else iterations
		)
		num_pi = self.cfg.num_pi_trajs
		action_dim = self.cfg.action_dim
		horizon = self._planning_horizon

		if num_pi > 0:
			pi_actions = torch.empty(
				horizon, batch_size, num_pi, action_dim, device=self.device
			)
			pi_state = root.unsqueeze(1).expand(-1, num_pi, -1).reshape(
				batch_size * num_pi, -1
			)
			pi_features = self.model.features(pi_state)
			for t in range(horizon):
				pi_action, _ = self.model.pi(pi_state, _features=pi_features)
				pi_actions[t] = pi_action.view(batch_size, num_pi, action_dim)
				if t < horizon - 1:
					pi_state = self.model.next(
						pi_state, pi_action, _features=pi_features
					)
					pi_features = self.model.features(pi_state)

		state = root.unsqueeze(1).expand(-1, num_samples, -1).reshape(
			batch_size * num_samples, -1
		)
		mean = (
			torch.zeros(batch_size, horizon, action_dim, device=self.device)
			if initial_mean is None
			else initial_mean.to(self.device).clone()
		)
		std = (
			torch.full(
				(batch_size, horizon, action_dim),
				self.cfg.max_std,
				dtype=torch.float32,
				device=self.device,
			)
			if initial_std is None
			else initial_std.to(self.device).clone()
		)
		actions = torch.empty(
			horizon,
			batch_size,
			num_samples,
			action_dim,
			device=self.device,
		)
		if num_pi > 0:
			actions[:, :, :num_pi] = pi_actions

		for _ in range(iterations):
			random = torch.randn(
				horizon,
				batch_size,
				num_samples - num_pi,
				action_dim,
				device=self.device,
			)
			sampled = (
				mean.permute(1, 0, 2).unsqueeze(2)
				+ std.permute(1, 0, 2).unsqueeze(2) * random
			).clamp(-1, 1)
			actions[:, :, num_pi:] = sampled

			value = self._estimate_planner_value(
				state, actions.reshape(horizon, batch_size * num_samples, action_dim)
			).view(batch_size, num_samples, 1).nan_to_num(0)
			elite_idxs = torch.topk(
				value.squeeze(-1), self.cfg.num_elites, dim=1
			).indices
			gather_idx = elite_idxs.unsqueeze(0).unsqueeze(-1).expand(
				horizon, -1, -1, action_dim
			)
			elite_actions = actions.gather(2, gather_idx)
			elite_value = value.gather(1, elite_idxs.unsqueeze(-1))

			max_value = elite_value.max(1, keepdim=True).values
			score = torch.exp(self.cfg.temperature * (elite_value - max_value))
			score = score / score.sum(1, keepdim=True)
			weights = score.unsqueeze(0)
			mean_hba = (
				(weights * elite_actions).sum(dim=2)
				/ (weights.sum(dim=2) + 1e-9)
			)
			std_hba = (
				(weights * (elite_actions - mean_hba.unsqueeze(2)) ** 2).sum(dim=2)
				/ (weights.sum(dim=2) + 1e-9)
			).sqrt().clamp(self.cfg.min_std, self.cfg.max_std)
			mean = mean_hba.permute(1, 0, 2)
			std = std_hba.permute(1, 0, 2)

		selected = math.gumbel_softmax_sample(score.squeeze(-1), dim=1)
		batch_idx = torch.arange(batch_size, device=self.device)
		action_seq = elite_actions[:, batch_idx, selected].permute(1, 0, 2)
		return action_seq, mean, std

	@torch.no_grad()
	def _reanalysis_search(self, obs, initial_mean=None, initial_std=None):
		"""Replay planner with the training search budget."""
		return self._planner_search(
			obs,
			initial_mean=initial_mean,
			initial_std=initial_std,
			num_samples=self.cfg.train_num_samples,
			iterations=self._train_iterations,
		)

	@torch.no_grad()
	def _plan(self, obs, t0=False, eval_mode=False, task=None):
		"""Online MPPI returning its selected sequence and final distribution."""
		self.model._assert_single_task(task)
		initial_mean = torch.zeros(
			1, self._planning_horizon, self.cfg.action_dim, device=self.device
		)
		if not t0:
			initial_mean[0, :-1] = self._prev_mean[1:]
		num_samples = (
			self.cfg.eval_num_samples
			if eval_mode
			else self.cfg.train_num_samples
		)
		iterations = (
			self._eval_iterations if eval_mode else self._train_iterations
		)
		action_seq, mean, std = self._planner_search(
			obs,
			initial_mean=initial_mean,
			num_samples=num_samples,
			iterations=iterations,
		)
		action = action_seq[0, 0]
		if not eval_mode:
			action = action + (
				self.cfg.exploration_noise_scale
				* std[0, 0]
				* torch.randn(self.cfg.action_dim, device=self.device)
			)
		self._prev_mean.copy_(mean[0])
		return action.clamp(-1, 1), action_seq[0], mean[0], std[0]

	@torch.no_grad()
	def act(
		self,
		obs,
		t0=False,
		eval_mode=False,
		task=None,
		return_plan_info=False,
	):
		"""Select an action and optionally expose next-state replay metadata."""
		obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
		self.model._assert_single_task(task)
		if self.cfg.mpc:
			action, action_seq, mean, std = self.plan(
				obs, t0=t0, eval_mode=eval_mode, task=task
			)
			action = action.cpu()
			if not return_plan_info:
				return action
			return action, {
				"action_seq": action_seq.detach().cpu(),
				"mean": mean.detach().cpu(),
				"std": std.detach().cpu(),
				"planner_version": self.planner_version,
			}

		state = self.model.encode(obs)
		action, info = self.model.pi(state)
		if eval_mode:
			action = info["mean"]
		action = action[0].cpu()
		return (action, None) if return_plan_info else action

	@torch.no_grad()
	def reanalyze(self, next_obs, initial_mean=None, initial_std=None):
		"""Batched replay MPC isolated from the online ``_prev_mean`` state."""
		next_obs = next_obs.to(self.device, non_blocking=True)
		if self.cfg.compile:
			# Reanalysis has its own compiled CUDA graph, separate from online MPC.
			torch.compiler.cudagraph_mark_step_begin()
		action_seq, mean, std = self.reanalysis_plan(
			next_obs, initial_mean=initial_mean, initial_std=initial_std
		)
		return {"action_seq": action_seq, "mean": mean, "std": std}

	@torch.no_grad()
	def _planner_td_target(
		self,
		next_state,
		reward,
		terminated,
		action_seq,
		valid,
		planner_std=None,
	):
		"""Compute the configured planner backup with the SA fallback target."""
		if self.cfg.td_target_noise > 0 and planner_std is None:
			raise ValueError(
				"planner_std is required when td_target_noise is positive."
			)

		def target_q_action(index):
			action = action_seq[..., index, :]
			if self.cfg.td_target_noise == 0:
				return action
			noise = planner_std[..., index, :] * torch.randn_like(action)
			return (action + self.cfg.td_target_noise * noise).clamp(-1, 1)

		features = self.model.features(next_state)
		fallback_action, _ = self.model.pi(next_state, _features=features)

		h = self.cfg.planner_backup_h
		if h == 0:
			# Select cached or fallback actions before Q evaluation. This is one
			# target-Q call and performs no imagined dynamics/reward rollout.
			backup_action = torch.where(
				valid.unsqueeze(-1), target_q_action(0), fallback_action
			)
			continuation = self.model.Q(
				next_state,
				backup_action,
				return_type="min",
				target=True,
				_features=features,
			)
			return reward + self.discount * (1 - terminated) * continuation

		fallback = reward + self.discount * (1 - terminated) * self.model.Q(
			next_state,
			fallback_action,
			return_type="min",
			target=True,
			_features=features,
		)
		if h > 0:
			state = next_state
			continuation = torch.zeros_like(reward)
			imagined_discount = 1.0
			termination = torch.zeros_like(reward)
			for j in range(h):
				step_features = self.model.features(state)
				step_reward = math.two_hot_inv(
					self.model.reward(
						state, action_seq[..., j, :], _features=step_features
					),
					self.cfg,
				)
				# h=H is a root-search target and therefore uses the existing
				# planner's learned-termination convention. Partial backups follow
				# the explicit G_h formula in the implementation specification.
				step_mask = 1 - termination if h == self.cfg.horizon else 1
				continuation = (
					continuation + imagined_discount * step_mask * step_reward
				)
				state = self.model.next(
					state, action_seq[..., j, :], _features=step_features
				)
				imagined_discount = imagined_discount * self.discount
				if h == self.cfg.horizon and self.cfg.episodic:
					next_features = self.model.features(state)
					termination = torch.clip(
						termination
						+ (
							self.model.termination(
								state, _features=next_features
							) > 0.5
						).float(),
						max=1.0,
					)

			terminal_features = self.model.features(state)
			if h < self.cfg.horizon:
				terminal_q = self.model.Q(
					state,
					target_q_action(h),
					return_type="min",
					target=True,
					_features=terminal_features,
				)
			else:
				if self.cfg.no_terminal_policy:
					terminal_action = target_q_action(self.cfg.horizon)
				else:
					terminal_action = self._planner_terminal_action(
						state, terminal_features
					)
				terminal_q = self.model.Q(
					state,
					terminal_action,
					return_type="avg",
					target=False,
					_features=terminal_features,
				)
			terminal_mask = 1 - termination if h == self.cfg.horizon else 1
			continuation = (
				continuation + imagined_discount * terminal_mask * terminal_q
			)

		planner_target = (
			reward + self.discount * (1 - terminated) * continuation
		)
		return torch.where(valid.unsqueeze(-1), planner_target, fallback)

	def update_pi(
		self,
		states,
		task,
		*,
		bc_states=None,
		planner_action_seq=None,
		planner_mean=None,
		planner_std=None,
		planner_valid=None,
		planner_age=None,
	):
		"""Update the legacy actor or distil its distribution from MPC labels."""
		if self.cfg.planner_policy_mode == "mppi_kl":
			if planner_mean is None or planner_std is None:
				raise ValueError("mppi_kl policy updates require planner mean and std.")
			features = self.model.features(bc_states).detach()
			_, info = self.model.pi(bc_states, task, _features=features)
			student_mean = info["mean"]
			student_std = info["log_std"].exp()
			teacher_mean = planner_mean[..., 0, :]
			teacher_std = planner_std[..., 0, :].clamp_min(1e-6)
			per_sample_kl = (
				torch.log(teacher_std / student_std)
				+ (student_std.square() + (student_mean - teacher_mean).square())
				/ (2 * teacher_std.square())
				- 0.5
			).mean(dim=-1)
			teacher_mask = planner_valid
			if self.cfg.planner_policy_max_age is not None:
				teacher_mask = teacher_mask & (
					planner_age <= self.cfg.planner_policy_max_age
				)
			weight = teacher_mask.to(per_sample_kl.dtype)
			# A seed/pretraining batch has no labels.  The clamped denominator then
			# yields a zero-gradient KL update without a Python branch, keeping the
			# compiled update graph stable.
			valid_count = weight.sum().clamp_min(1)
			kl_loss = (per_sample_kl * weight).sum() / valid_count
			# RunningScale tracks the first rollout step, matching TD-MPC2's
			# existing actor-Q normalization convention.
			self.planner_policy_scale.update(
				(per_sample_kl[0] * weight[0]).detach().unsqueeze(-1)
			)
			scaled_kl = kl_loss / self.planner_policy_scale.value
			entropy = (info["scaled_entropy"] * weight.unsqueeze(-1)).sum()
			entropy = entropy / (valid_count * info["scaled_entropy"].shape[-1])
			pi_loss = (
				self.cfg.planner_policy_kl_coef * scaled_kl
				- self.cfg.planner_policy_entropy_coef * entropy
			)
			pi_loss.backward()
			pi_grad_norm = torch.nn.utils.clip_grad_norm_(
				self.model._pi.parameters(), self.cfg.grad_clip_norm
			)
			self.pi_optim.step()
			self.pi_optim.zero_grad(set_to_none=True)
			return {
				"pi_loss": pi_loss,
				"pi_base_loss": scaled_kl,
				"pi_grad_norm": pi_grad_norm,
				"pi_entropy": info["entropy"],
				"pi_scaled_entropy": info["scaled_entropy"],
				"pi_scale": self.planner_policy_scale.value,
				"planner_policy_kl_raw": kl_loss,
				"planner_policy_kl_scaled": scaled_kl,
				"planner_policy_entropy_bonus": entropy,
				"planner_policy_valid_frac": weight.mean(),
				"planner_policy_student_std_mean": student_std.mean(),
				"planner_policy_teacher_std_mean": (
					teacher_std * weight.unsqueeze(-1)
				).sum() / (valid_count * teacher_std.shape[-1]),
				"planner_policy_student_teacher_std_ratio": (
					student_std * weight.unsqueeze(-1)
				).sum()
				/ (teacher_std * weight.unsqueeze(-1)).sum().clamp_min(1e-6),
				"planner_policy_mean_mse": (
					(student_mean - teacher_mean).square().mean(dim=-1) * weight
				).sum() / valid_count,
			}

		if self.cfg.planner_bc_coef == 0:
			info = super().update_pi(states, task)
			zero = torch.zeros((), device=self.device)
			info.update({
				"planner_bc_loss": zero,
				"planner_bc_valid_frac": zero,
			})
			return info

		features = self.model.features(states).detach()
		action, info = self.model.pi(states, task, _features=features)
		qs = self.model.Q(
			states,
			action,
			task,
			return_type="avg",
			detach=True,
			_features=features,
		)
		self.scale.update(qs[0])
		qs = self.scale(qs)
		rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
		base_loss = (
			-(self.cfg.entropy_coef * info["scaled_entropy"] + qs)
			.mean(dim=(1, 2)) * rho
		).mean()

		bc_features = self.model.features(bc_states).detach()
		_, bc_info = self.model.pi(bc_states, task, _features=bc_features)
		bc_mask = planner_valid
		if self.cfg.planner_bc_max_age is not None:
			bc_mask = bc_mask & (planner_age <= self.cfg.planner_bc_max_age)
		per_sample_bc = (
			bc_info["mean"] - planner_action_seq[..., 0, :]
		).square().mean(dim=-1)
		bc_weight = bc_mask.to(per_sample_bc.dtype)
		bc_loss = (per_sample_bc * bc_weight).sum() / bc_weight.sum().clamp_min(1)
		pi_loss = base_loss + self.cfg.planner_bc_coef * bc_loss
		pi_loss.backward()
		pi_grad_norm = torch.nn.utils.clip_grad_norm_(
			self.model._pi.parameters(), self.cfg.grad_clip_norm
		)
		self.pi_optim.step()
		self.pi_optim.zero_grad(set_to_none=True)
		return {
			"pi_loss": pi_loss,
			"pi_base_loss": base_loss,
			"pi_grad_norm": pi_grad_norm,
			"pi_entropy": info["entropy"],
			"pi_scaled_entropy": info["scaled_entropy"],
			"pi_scale": self.scale.value,
			"planner_bc_loss": bc_loss,
			"planner_bc_valid_frac": bc_weight.mean(),
		}

	def _update(
		self,
		obs,
		action,
		reward,
		terminated,
		planner_action_seq,
		planner_mean,
		planner_std,
		planner_valid,
		planner_age,
		planner_target_valid=None,
		task=None,
		log_this_step: bool = False,
	):
		"""SA update with planner targets; parent algorithm remains untouched."""
		self.model._assert_single_task(task)
		if planner_target_valid is None:
			planner_target_valid = planner_valid
		with torch.no_grad():
			next_state = self.model.encode(obs[1:], task)
			td_targets = self._planner_td_target(
				next_state,
				reward,
				terminated,
				planner_action_seq,
				planner_target_valid,
				planner_std,
			)

		self.model.train()
		state_dim = self.cfg.obs_shape["state"][0]
		states = torch.empty(
			self.cfg.horizon + 1,
			self.cfg.batch_size,
			state_dim,
			device=self.device,
			dtype=obs.dtype,
		)
		state = self.model.encode(obs[0], task)
		states[0] = state
		state_loss = torch.zeros((), device=self.device, dtype=obs.dtype)
		for t, (_action, target_next_state) in enumerate(
			zip(action.unbind(0), next_state.unbind(0))
		):
			state = self.model.next(state, _action, task)
			if self.cfg.sa_state_loss:
				step_loss = F.smooth_l1_loss(
					state,
					target_next_state,
					beta=self.cfg.sa_state_loss_beta,
				)
			else:
				step_loss = F.mse_loss(state, target_next_state)
			state_loss = state_loss + step_loss * self.cfg.sa_state_rho ** t
			states[t + 1] = state

		model_states = states[:-1]
		model_features = self.model.features(model_states)
		qs = self.model.Q(
			model_states,
			action,
			task,
			return_type="all",
			_features=model_features,
		)
		reward_preds = self.model.reward(
			model_states, action, task, _features=model_features
		)
		if self.cfg.episodic:
			term_features = self.model.features(states[1:])
			termination_pred = self.model.termination(
				states[1:], task, unnormalized=True, _features=term_features
			)

		reward_loss = torch.zeros((), device=self.device, dtype=obs.dtype)
		value_loss = torch.zeros((), device=self.device, dtype=obs.dtype)
		for t, (reward_pred_t, reward_t, td_target_t, qs_t) in enumerate(zip(
			reward_preds.unbind(0),
			reward.unbind(0),
			td_targets.unbind(0),
			qs.unbind(1),
		)):
			reward_loss = reward_loss + (
				math.soft_ce(reward_pred_t, reward_t, self.cfg).mean()
				* self.cfg.rho ** t
			)
			for q_t in qs_t.unbind(0):
				value_loss = value_loss + (
					math.soft_ce(q_t, td_target_t, self.cfg).mean()
					* self.cfg.rho ** t
				)

		state_loss = state_loss / self.cfg.horizon
		reward_loss = reward_loss / self.cfg.horizon
		if self.cfg.episodic:
			termination_loss = F.binary_cross_entropy_with_logits(
				termination_pred, terminated
			)
		else:
			termination_loss = torch.zeros(
				(), device=self.device, dtype=obs.dtype
			)
		value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
		total_loss = (
			self._effective_sa_state_coef * state_loss
			+ self.cfg.reward_coef * reward_loss
			+ self.cfg.termination_coef * termination_loss
			+ self.cfg.value_coef * value_loss
		)

		diagnostics = (
			self._state_diagnostics(states.detach(), obs)
			if log_this_step
			else {}
		)
		total_loss.backward()
		if log_this_step:
			diagnostics.update({
				"feature_encoder_grad_norm": self._module_grad_norm(
					self.model._encoder, self.device
				),
				"dynamics_grad_norm": self._module_grad_norm(
					self.model._dynamics, self.device
				),
			})
		grad_norm = torch.nn.utils.clip_grad_norm_(
			self.model.parameters(), self.cfg.grad_clip_norm
		)
		self.optim.step()
		self.optim.zero_grad(set_to_none=True)

		pi_info = self.update_pi(
			states.detach(),
			task,
			bc_states=next_state.detach(),
			planner_action_seq=planner_action_seq,
			planner_mean=planner_mean,
			planner_std=planner_std,
			planner_valid=planner_valid,
			planner_age=planner_age,
		)
		self.optim.zero_grad(set_to_none=True)
		self.model.soft_update_target_Q()
		self.model.eval()

		valid_weight = planner_valid.to(obs.dtype)
		valid_count = valid_weight.sum().clamp_min(1)
		target_valid_weight = planner_target_valid.to(obs.dtype)
		age = planner_age.to(obs.dtype)
		info = {
			"consistency_loss": state_loss,
			"state_loss": state_loss,
			"reward_loss": reward_loss,
			"value_loss": value_loss,
			"termination_loss": termination_loss,
			"total_loss": total_loss,
			"grad_norm": grad_norm,
			"planner_label_valid_frac": valid_weight.mean(),
			"planner_target_used_frac": target_valid_weight.mean(),
			"planner_target_stale_fallback_frac": (
				planner_valid & ~planner_target_valid
			).to(obs.dtype).mean(),
			"planner_target_invalid_fallback_frac": (
				~planner_valid
			).to(obs.dtype).mean(),
			"planner_label_age_mean": (age * valid_weight).sum() / valid_count,
			"planner_label_age_max": torch.where(
				planner_valid, age, torch.zeros_like(age)
			).max(),
			"planner_backup_h": torch.as_tensor(
				self.cfg.planner_backup_h, device=self.device, dtype=obs.dtype
			),
		}
		if self.cfg.episodic:
			info.update(math.termination_statistics(
				torch.sigmoid(termination_pred[-1]), terminated[-1]
			))
		info.update(pi_info)
		info.update(diagnostics)
		return {
			key: value.detach().mean()
			if isinstance(value, torch.Tensor)
			else torch.tensor(value, device=self.device)
			for key, value in info.items()
		}

	def _q_action_grad_norm(self, next_obs, first_action):
		"""Return ||d target-Q / da|| without accumulating parameter grads."""
		self._q_action_grad_score_calls += 1
		with torch.enable_grad():
			state = self.model.encode(next_obs).detach()
			features = self.model.features(state).detach()
			action = first_action.detach().clone().requires_grad_(True)
			q = self.model.Q(
				state,
				action,
				return_type="min",
				target=True,
				_features=features,
			)
			gradient = torch.autograd.grad(q.sum(), action, only_inputs=True)[0]
		return gradient.norm(2, dim=-1).detach()

	def _update_diagnostic_emas(self, values, *, value_diagnostics=False):
		"""Update persistent event diagnostics without relying on log alignment."""
		counter = (
			self._planner_value_ema_updates
			if value_diagnostics
			else self._reanalyze_ema_updates
		)
		initialized = int(counter.item()) > 0
		for name, value in values.items():
			buffer = getattr(self, f"_{name}_ema")
			value = torch.as_tensor(value, device=self.device, dtype=buffer.dtype)
			if initialized:
				buffer.lerp_(value, self.cfg.planner_diagnostics_ema)
			else:
				buffer.copy_(value)
		counter.add_(1)

	def _persistent_diagnostic_metrics(self):
		metrics = {
			"reanalyze_events_total": self._reanalyze_events_total,
			"reanalyze_labels_total": self._reanalyze_labels_total,
		}
		for name in self._REANALYSIS_EMA_NAMES + self._PLANNER_VALUE_EMA_NAMES:
			metrics[f"{name}_ema"] = getattr(self, f"_{name}_ema")
		return metrics

	def _empty_reanalysis_metrics(self):
		metrics = {
			"reanalyze_event": 0.0,
			"planner_label_age_reanalyzed_mean": 0.0,
			"reanalyze_count": 0.0,
			"reanalyze_score_mean": 0.0,
			"reanalyze_score_max": 0.0,
		}
		metrics.update(self._persistent_diagnostic_metrics())
		if self.cfg.reanalyze_beta > 0:
			metrics.update({
				"reanalyze_q_action_grad_norm_mean": 0.0,
				"reanalyze_q_action_grad_norm_max": 0.0,
			})
		return metrics

	def _maybe_reanalyze(self, buffer, batch, replay_info, current_version):
		"""Refresh a deduplicated top-k subset of the current sampled batch."""
		metrics = self._empty_reanalysis_metrics()
		if (
			self.cfg.reanalyze_interval == 0
			or self.cfg.reanalyze_batch_size == 0
			or current_version < self.cfg.reanalyze_start_update
			or current_version % self.cfg.reanalyze_interval != 0
		):
			return metrics
		reanalysis_wall_start = perf_counter()

		storage_indices = replay_info["storage_indices"][1:].reshape(-1)
		valid = batch.next_mpc_valid.reshape(-1)
		reanalyzable = batch.next_mpc_reanalyzable.reshape(-1)
		terminated = batch.terminated.reshape(-1) > 0.5
		versions = batch.next_mpc_version.reshape(-1)
		indices_cpu = storage_indices.detach().cpu().tolist()
		valid_cpu = valid.detach().cpu().tolist()
		eligible_cpu = (reanalyzable & ~terminated).detach().cpu().tolist()
		versions_cpu = versions.detach().cpu().tolist()

		seen = set()
		invalid_positions = []
		valid_positions = []
		for position, storage_index in enumerate(indices_cpu):
			if not eligible_cpu[position] or storage_index in seen:
				continue
			seen.add(storage_index)
			if valid_cpu[position]:
				valid_positions.append(position)
			else:
				invalid_positions.append(position)

		# reanalyze_batch_size is per rollout step; the batch holds H steps.
		budget = self.cfg.reanalyze_batch_size * self.cfg.horizon
		selected_positions = invalid_positions[:budget]
		selected_scores = [0.0] * len(selected_positions)
		selected_ages = [0.0] * len(selected_positions)
		remaining = budget - len(selected_positions)
		grad_norms = None
		if remaining > 0 and valid_positions:
			ages = [
				max(0, current_version - int(versions_cpu[position]))
				for position in valid_positions
			]
			if self.cfg.random_reanalyze:
				# Keep invalid labels above mandatory, then randomly sample the
				# remaining valid labels instead of ranking them by reanalysis score.
				order = torch.randperm(
					len(valid_positions), device=self.device
				).cpu().tolist()
				scores = [0.0] * len(valid_positions)
			elif self.cfg.reanalyze_beta == 0:
				# Direct age ranking: this branch creates no Q autograd graph.
				if self.cfg.reanalyze_alpha > 0:
					order = sorted(
						range(len(valid_positions)),
						key=lambda i: (-ages[i], valid_positions[i]),
					)
				else:
					order = list(range(len(valid_positions)))
				scores = [self.cfg.reanalyze_alpha * age * age for age in ages]
			else:
				candidate = torch.as_tensor(
					valid_positions, dtype=torch.long, device=self.device
				)
				next_obs = batch.obs[1:].reshape(
					-1, batch.obs.shape[-1]
				)[candidate]
				first_action = batch.next_mpc_action_seq.reshape(
					-1, self._planning_horizon, self.cfg.action_dim
				)[candidate, 0]
				grad_norms = self._q_action_grad_norm(next_obs, first_action)
				score_grad = grad_norms
				if self.cfg.reanalyze_grad_normalize:
					grad_mean = grad_norms.mean()
					if self._reanalyze_grad_ema.item() == 0:
						self._reanalyze_grad_ema.copy_(grad_mean)
					else:
						self._reanalyze_grad_ema.lerp_(grad_mean, 0.01)
					score_grad = grad_norms / (
						self._reanalyze_grad_ema + 1e-6
					)
				age_tensor = torch.as_tensor(
					ages, dtype=score_grad.dtype, device=self.device
				)
				score_tensor = (
					self.cfg.reanalyze_alpha * age_tensor.square()
					+ self.cfg.reanalyze_beta * age_tensor * score_grad
				)
				scores = score_tensor.detach().cpu().tolist()
				order = sorted(
					range(len(valid_positions)),
					key=lambda i: (-scores[i], valid_positions[i]),
				)
			for rank in order[:remaining]:
				selected_positions.append(valid_positions[rank])
				selected_scores.append(float(scores[rank]))
				selected_ages.append(float(ages[rank]))

		if not selected_positions:
			return metrics

		selected = torch.as_tensor(
			selected_positions, dtype=torch.long, device=self.device
		)
		flat_obs = batch.obs[1:].reshape(-1, batch.obs.shape[-1])
		flat_seq = batch.next_mpc_action_seq.reshape(
			-1, self._planning_horizon, self.cfg.action_dim
		)
		flat_mean = batch.next_mpc_mean.reshape(
			-1, self._planning_horizon, self.cfg.action_dim
		)
		flat_std = batch.next_mpc_std.reshape(
			-1, self._planning_horizon, self.cfg.action_dim
		)
		flat_version = batch.next_mpc_version.reshape(-1)
		flat_valid = batch.next_mpc_valid.reshape(-1)
		old_seq = flat_seq[selected].clone()
		old_mean = flat_mean[selected].clone()
		old_std = flat_std[selected].clone()
		old_valid = flat_valid[selected].clone()

		initial_mean = initial_std = None
		if self.cfg.reanalyze_warm_start:
			# Reuse the cached center, but deliberately reopen the search
			# distribution. Reusing a converged cached std can trap reanalysis
			# near an action optimized by an older model.
			initial_mean = torch.where(
				old_valid[:, None, None], old_mean, torch.zeros_like(old_mean)
			)
			initial_std = torch.full_like(
				old_std, self.cfg.max_std
			)

		start_event = torch.cuda.Event(enable_timing=True)
		end_event = torch.cuda.Event(enable_timing=True)
		start_event.record()
		refreshed = self.reanalyze(
			flat_obs[selected], initial_mean=initial_mean, initial_std=initial_std
		)
		selected_storage = storage_indices[selected.to(storage_indices.device)]
		buffer.update_planner_fields(
			selected_storage,
			refreshed["action_seq"],
			refreshed["mean"],
			refreshed["std"],
			current_version,
		)
		# Mutate every occurrence of each selected storage index before entering
		# the compiled update. Overlapping sampled slices can contain the same
		# transition more than once; all such occurrences must consume the same
		# refreshed label even though replay is written only once.
		selected_index_values = [indices_cpu[position] for position in selected_positions]
		batch_positions = []
		refresh_sources = []
		for source, storage_index in enumerate(selected_index_values):
			for position, candidate_index in enumerate(indices_cpu):
				if candidate_index == storage_index:
					batch_positions.append(position)
					refresh_sources.append(source)
		batch_positions = torch.as_tensor(
			batch_positions, dtype=torch.long, device=self.device
		)
		refresh_sources = torch.as_tensor(
			refresh_sources, dtype=torch.long, device=self.device
		)
		flat_seq[batch_positions] = refreshed["action_seq"][refresh_sources]
		flat_mean[batch_positions] = refreshed["mean"][refresh_sources]
		flat_std[batch_positions] = refreshed["std"][refresh_sources]
		flat_version[batch_positions] = current_version
		flat_valid[batch_positions] = True
		end_event.record()
		end_event.synchronize()

		score_tensor = torch.as_tensor(selected_scores, device=self.device)
		event_wall_ms = max(
			start_event.elapsed_time(end_event),
			1e3 * (perf_counter() - reanalysis_wall_start),
		)
		action_drift = (
			old_seq[:, 0] - refreshed["action_seq"][:, 0]
		).norm(2, dim=-1).mean()
		mean_drift = (
			old_mean - refreshed["mean"]
		).flatten(1).norm(2, dim=-1).mean()
		min_std_threshold = self.cfg.min_std + 1e-6
		event_ema_values = {
			"reanalyze_wall_ms": event_wall_ms,
			"cached_vs_refreshed_first_action_l2": action_drift,
			"cached_vs_refreshed_mean_l2": mean_drift,
			"reanalyze_cached_std_mean": old_std.mean(),
			"reanalyze_refreshed_std_mean": refreshed["std"].mean(),
			"reanalyze_cached_min_std_frac": (
				old_std <= min_std_threshold
			).float().mean(),
			"reanalyze_refreshed_min_std_frac": (
				refreshed["std"] <= min_std_threshold
			).float().mean(),
		}
		self._update_diagnostic_emas(event_ema_values)
		self._reanalyze_events_total.add_(1)
		self._reanalyze_labels_total.add_(len(selected_positions))
		self._last_update_reanalyzed = True
		metrics.update({
			"reanalyze_event": 1.0,
			"planner_label_age_reanalyzed_mean": sum(selected_ages) / len(selected_ages),
			"reanalyze_count": float(len(selected_positions)),
			"reanalyze_event_wall_ms": event_wall_ms,
			"reanalyze_score_mean": score_tensor.mean(),
			"reanalyze_score_max": score_tensor.max(),
			"cached_vs_refreshed_first_action_l2": action_drift,
			"cached_vs_refreshed_mean_l2": mean_drift,
			"reanalyze_cached_std_mean": old_std.mean(),
			"reanalyze_refreshed_std_mean": refreshed["std"].mean(),
			"reanalyze_cached_min_std_frac": event_ema_values[
				"reanalyze_cached_min_std_frac"
			],
			"reanalyze_refreshed_min_std_frac": event_ema_values[
				"reanalyze_refreshed_min_std_frac"
			],
		})
		metrics.update(self._persistent_diagnostic_metrics())
		if grad_norms is not None:
			metrics.update({
				"reanalyze_q_action_grad_norm_mean": grad_norms.mean(),
				"reanalyze_q_action_grad_norm_max": grad_norms.max(),
			})
		return metrics

	def _planner_target_valid_mask(self, valid, age):
		"""Apply the optional target-age cutoff without changing BC eligibility."""
		if self.cfg.planner_target_max_age is None:
			return valid
		return valid & (age <= self.cfg.planner_target_max_age)

	@staticmethod
	def _masked_age_percentiles(age, valid):
		"""Compute fixed-shape nearest-rank percentiles for valid planner labels."""
		flat_age = age.float().reshape(-1)
		flat_valid = valid.reshape(-1)
		ordered = torch.sort(torch.where(
			flat_valid, flat_age, torch.full_like(flat_age, float("inf"))
		)).values
		count = flat_valid.sum()
		quantiles = torch.tensor(
			[0.50, 0.90, 0.99], device=age.device, dtype=flat_age.dtype
		)
		ranks = ((count - 1).clamp_min(0) * quantiles).round().long()
		values = ordered.gather(0, ranks)
		return torch.where(count > 0, values, torch.zeros_like(values))

	@torch.no_grad()
	def _planner_value_diagnostics(self, batch, target_valid):
		"""Compare MPC and policy actions under one shared target-Q ensemble."""
		next_state = self.model.encode(batch.obs[1:])
		features = self.model.features(next_state)
		policy_action, _ = self.model.pi(next_state, _features=features)
		mpc_action = batch.next_mpc_action_seq[..., 0, :]
		q_mpc = math.two_hot_inv(
			self.model.Q(
				next_state,
				mpc_action,
				return_type="all",
				target=True,
				_features=features,
			),
			self.cfg,
		).mean(0)
		q_pi = math.two_hot_inv(
			self.model.Q(
				next_state,
				policy_action,
				return_type="all",
				target=True,
				_features=features,
			),
			self.cfg,
		).mean(0)
		weight = target_valid.to(q_mpc.dtype).unsqueeze(-1)
		denominator = weight.sum().clamp_min(1)
		q_gap = q_mpc - q_pi
		td_gap = self.discount * (1 - batch.terminated) * q_gap
		values = {
			"planner_q_mpc_minus_pi": (q_gap * weight).sum() / denominator,
			"planner_td_mpc_minus_pi": (td_gap * weight).sum() / denominator,
			"planner_td_mpc_pi_abs_diff": (
				td_gap.abs() * weight
			).sum() / denominator,
		}
		self._update_diagnostic_emas(values, value_diagnostics=True)
		return {
			f"{name}_ema": getattr(self, f"_{name}_ema")
			for name in self._PLANNER_VALUE_EMA_NAMES
		}

	def update(self, buffer, log_diagnostics=True):
		"""Sample, optionally reanalyze, then immediately update the model."""
		timing = {}
		self._last_update_reanalyzed = False
		if not self._norm_initialized:
			start = perf_counter()
			self.model.state_norm.fit(self._all_replay_states(buffer))
			self._norm_initialized = True
			timing["state_norm_fit_submit_ms"] = 1e3 * (perf_counter() - start)

		start = perf_counter()
		batch, replay_info = buffer.sample(return_info=True)
		timing["replay_sample_submit_ms"] = 1e3 * (perf_counter() - start)
		if batch.task is not None:
			raise NotImplementedError(
				"Planner-consistent SA-TD-MPC2 supports single-task replay only."
			)
		if self._sa_update_count_cpu < self.cfg.sa_norm_freeze_updates:
			start = perf_counter()
			self.model.state_norm.update(batch.obs)
			timing["state_norm_submit_ms"] = 1e3 * (perf_counter() - start)

		self._sa_update_count.add_(1)
		self._sa_update_count_cpu += 1
		self._planner_update_count.add_(1)
		self._planner_update_count_cpu += 1
		current_version = self._planner_update_count_cpu
		reanalysis_metrics = self._maybe_reanalyze(
			buffer, batch, replay_info, current_version
		)
		planner_age = (
			current_version - batch.next_mpc_version
		).clamp_min(0)
		planner_target_valid = self._planner_target_valid_mask(
			batch.next_mpc_valid, planner_age
		)
		age_p50, age_p90, age_p99 = self._masked_age_percentiles(
			planner_age, batch.next_mpc_valid
		)
		log_this_step = self.cfg.sa_log_diagnostics and log_diagnostics

		torch.compiler.cudagraph_mark_step_begin()
		start = perf_counter()
		result = self._update(
			batch.obs,
			batch.action,
			batch.reward,
			batch.terminated,
			batch.next_mpc_action_seq,
			batch.next_mpc_mean,
			batch.next_mpc_std,
			batch.next_mpc_valid,
			planner_age,
			planner_target_valid=planner_target_valid,
			log_this_step=log_this_step,
		)
		timing["compiled_update_submit_ms"] = 1e3 * (perf_counter() - start)
		if self._last_update_reanalyzed:
			timing["reanalyze_event_wall_ms"] = float(
				reanalysis_metrics["reanalyze_event_wall_ms"]
			)
		result.update({
			key: value.detach().float().mean()
			if isinstance(value, torch.Tensor)
			else torch.tensor(value, device=self.device, dtype=torch.float32)
			for key, value in reanalysis_metrics.items()
		})
		if (
			log_diagnostics
			and current_version % self.cfg.planner_diagnostics_interval == 0
		):
			result.update(self._planner_value_diagnostics(
				batch, planner_target_valid
			))
		result.update({
			"planner_label_age_p50": age_p50,
			"planner_label_age_p90": age_p90,
			"planner_label_age_p99": age_p99,
		})
		self._last_runtime_timing = timing
		return result

	def save(self, fp) -> None:
		"""Save model plus both state-normalizer and planner version counters."""
		diagnostic_names = (
			"_reanalyze_events_total",
			"_reanalyze_labels_total",
			"_reanalyze_ema_updates",
			"_planner_value_ema_updates",
		) + tuple(
			f"_{name}_ema"
			for name in self._REANALYSIS_EMA_NAMES + self._PLANNER_VALUE_EMA_NAMES
		)
		torch.save({
			"state_anchored_checkpoint_version": self._CHECKPOINT_VERSION,
			"planner_consistent_checkpoint_version": self._PLANNER_CHECKPOINT_VERSION,
			"model": self.model.state_dict(),
			"sa_update_count": self._sa_update_count.detach().cpu(),
			"planner_update_count": self._planner_update_count.detach().cpu(),
			"reanalyze_grad_ema": self._reanalyze_grad_ema.detach().cpu(),
			"planner_diagnostics": {
				name: getattr(self, name).detach().cpu()
				for name in diagnostic_names
			},
		}, fp)

	def load(self, fp) -> None:
		"""Restore a planner-consistent checkpoint and its label version clock."""
		if isinstance(fp, dict):
			checkpoint = fp
		else:
			checkpoint = torch.load(
				fp,
				map_location=torch.get_default_device(),
				weights_only=False,
			)
		if checkpoint.get(
			"planner_consistent_checkpoint_version"
		) != self._PLANNER_CHECKPOINT_VERSION:
			raise RuntimeError(
				"Incompatible planner-consistent State-Anchored checkpoint."
			)
		if "planner_update_count" not in checkpoint:
			raise RuntimeError("Planner update counter is missing from checkpoint.")
		super().load(checkpoint)
		self._planner_update_count.copy_(torch.as_tensor(
			checkpoint["planner_update_count"],
			device=self.device,
			dtype=torch.long,
		))
		self._planner_update_count_cpu = int(
			checkpoint["planner_update_count"].item()
		)
		if "reanalyze_grad_ema" in checkpoint:
			self._reanalyze_grad_ema.copy_(torch.as_tensor(
				checkpoint["reanalyze_grad_ema"],
				device=self.device,
				dtype=self._reanalyze_grad_ema.dtype,
			))
		for name, value in checkpoint.get("planner_diagnostics", {}).items():
			if hasattr(self, name):
				buffer = getattr(self, name)
				buffer.copy_(torch.as_tensor(
					value, device=self.device, dtype=buffer.dtype
				))
