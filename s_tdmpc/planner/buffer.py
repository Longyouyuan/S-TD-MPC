"""Replay support for next-state MPC planner labels."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchrl.data.replay_buffers import LazyTensorStorage, ReplayBuffer

from common.buffer import Buffer


@dataclass
class PlannerReplayBatch:
	"""A training batch with planner labels aligned to ``obs[1:]``."""

	obs: torch.Tensor
	action: torch.Tensor
	reward: torch.Tensor
	terminated: torch.Tensor
	task: torch.Tensor | None
	next_mpc_action_seq: torch.Tensor
	next_mpc_mean: torch.Tensor
	next_mpc_std: torch.Tensor
	next_mpc_version: torch.Tensor
	next_mpc_valid: torch.Tensor
	next_mpc_reanalyzable: torch.Tensor


class InteractionArchiveBuffer:
	"""CPU-only archive of every training interaction, never sampled online."""

	_VERSION = 1
	_FIELDS = ("obs", "action", "reward", "terminated", "task")

	def __init__(self, cfg):
		# OnlineTrainer currently executes steps + 1 actions. Each episode also
		# contributes one reset-observation row, which carries no action.
		num_interactions = int(cfg.steps) + 1
		if cfg.episodic:
			max_episodes = num_interactions
		else:
			episode_length = int(cfg.episode_length)
			max_episodes = (
				num_interactions + episode_length - 1
			) // episode_length
		self._capacity = num_interactions + max_episodes
		self._buffer = None
		self._num_eps = 0
		self._num_interactions = 0

	@property
	def num_interactions(self):
		return self._num_interactions

	def _init(self):
		return ReplayBuffer(
			storage=LazyTensorStorage(self._capacity, device="cpu"),
			pin_memory=False,
			prefetch=0,
			batch_size=1,
		)

	def add_episode(self, td, *, truncated: bool) -> None:
		"""Archive one ordered episode or final partial episode."""
		num_rows = len(td)
		if num_rows <= 1:
			return
		if self._buffer is None:
			self._buffer = self._init()
		if len(self._buffer) + num_rows > self._capacity:
			raise RuntimeError(
				"Interaction archive capacity is too small; refusing to overwrite "
				"previous interactions."
			)

		archived = td.select(*self._FIELDS, strict=False).clone()
		archived.set(
			"episode",
			torch.full((num_rows,), self._num_eps, dtype=torch.long),
		)
		global_step = torch.full((num_rows,), -1, dtype=torch.long)
		global_step[1:] = torch.arange(
			self._num_interactions,
			self._num_interactions + num_rows - 1,
			dtype=torch.long,
		)
		archived.set("global_step", global_step)
		archived.set(
			"timestep", torch.arange(-1, num_rows - 1, dtype=torch.long)
		)
		truncated_rows = torch.zeros(num_rows, dtype=torch.bool)
		truncated_rows[-1] = truncated
		archived.set("truncated", truncated_rows)

		self._buffer.extend(archived)
		self._num_eps += 1
		self._num_interactions += num_rows - 1

	def save(self, fp) -> None:
		"""Save the complete interaction archive to one file."""
		if self._buffer is None:
			raise RuntimeError("Cannot save an empty interaction archive.")
		torch.save({
			"interaction_archive_version": self._VERSION,
			"replay_buffer": self._buffer.state_dict(),
			"num_eps": self._num_eps,
			"num_interactions": self._num_interactions,
			"capacity": self._capacity,
		}, fp)


class PlannerBuffer(Buffer):
	"""TD-MPC2 replay buffer with optional planner-label storage fields."""

	def __init__(self, cfg, archive_buffer=None):
		super().__init__(cfg)
		self.archive_buffer = archive_buffer

	def add(self, td):
		num_eps = super().add(td)
		if self.archive_buffer is not None:
			terminated = bool(td.get("terminated")[-1].item())
			self.archive_buffer.add_episode(td, truncated=not terminated)
		return num_eps

	def _prepare_batch(self, td):
		# Rows 1..H contain (action_t, reward_t, obs_{t+1}); planner fields
		# on those same rows therefore belong to obs_{t+1}, never obs_t.
		td = td.select(
			"obs",
			"action",
			"reward",
			"terminated",
			"task",
			"next_mpc_action_seq",
			"next_mpc_mean",
			"next_mpc_std",
			"next_mpc_version",
			"next_mpc_valid",
			"next_mpc_reanalyzable",
			strict=False,
		).to(self._device, non_blocking=True)
		obs = td.get("obs").contiguous()
		action = td.get("action")[1:].contiguous()
		reward = td.get("reward")[1:].unsqueeze(-1).contiguous()
		terminated = td.get("terminated", None)
		if terminated is None:
			terminated = torch.zeros_like(reward)
		else:
			terminated = terminated[1:].unsqueeze(-1).contiguous()
		task = td.get("task", None)
		if task is not None:
			task = task[0].contiguous()
		return PlannerReplayBatch(
			obs=obs,
			action=action,
			reward=reward,
			terminated=terminated,
			task=task,
			next_mpc_action_seq=td.get("next_mpc_action_seq")[1:].contiguous(),
			next_mpc_mean=td.get("next_mpc_mean")[1:].contiguous(),
			next_mpc_std=td.get("next_mpc_std")[1:].contiguous(),
			next_mpc_version=td.get("next_mpc_version")[1:].contiguous(),
			next_mpc_valid=td.get("next_mpc_valid")[1:].contiguous(),
			next_mpc_reanalyzable=td.get(
				"next_mpc_reanalyzable"
			)[1:].contiguous(),
		)

	def update_planner_fields(
		self,
		storage_indices,
		action_seq,
		mean,
		std,
		version,
	):
		"""Atomically replace planner fields at unique replay indices."""
		indices = storage_indices.detach().cpu()
		stored = self._buffer[indices]
		device = stored.device
		stored.set("next_mpc_action_seq", action_seq.detach().to(device))
		stored.set("next_mpc_mean", mean.detach().to(device))
		stored.set("next_mpc_std", std.detach().to(device))
		stored.set("next_mpc_version", torch.full(
			(len(indices),),
			int(version),
			dtype=torch.long,
			device=device,
		))
		stored.set("next_mpc_valid", torch.ones(
			len(indices), dtype=torch.bool, device=device
		))
		# ReplayBuffer.__setitem__ holds TorchRL's replay lock. Callers
		# deduplicate indices so overlapping sampled slices are deterministic.
		self._buffer[indices] = stored
