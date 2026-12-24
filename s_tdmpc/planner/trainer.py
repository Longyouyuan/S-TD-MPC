"""Online collection with next-control-step planner-label backfill."""

from __future__ import annotations

import torch

from trainer.online_trainer import OnlineTrainer


class PlannerConsistentOnlineTrainer(OnlineTrainer):
	"""Collect next-state planner labels without an extra MPC invocation."""

	def to_td(self, obs, action=None, reward=None, terminated=None):
		td = super().to_td(obs, action, reward, terminated)
		planning_horizon = self.cfg.horizon + int(self.cfg.no_terminal_policy)
		shape = (1, planning_horizon, self.cfg.action_dim)
		td.set("next_mpc_action_seq", torch.zeros(shape, dtype=torch.float32))
		td.set("next_mpc_mean", torch.zeros(shape, dtype=torch.float32))
		td.set("next_mpc_std", torch.zeros(shape, dtype=torch.float32))
		td.set("next_mpc_version", torch.full((1,), -1, dtype=torch.long))
		td.set("next_mpc_valid", torch.zeros(1, dtype=torch.bool))
		td.set("next_mpc_reanalyzable", torch.ones(1, dtype=torch.bool))
		return td

	def act(self, obs, t0=False, eval_mode=False):
		if eval_mode:
			return self.agent.act(obs, t0=t0, eval_mode=True)
		action, plan_info = self.agent.act(
			obs, t0=t0, eval_mode=False, return_plan_info=True
		)
		# The current observation is stored in the last row. Except for an
		# episode's reset row, that row is the preceding transition's next
		# observation, so the naturally occurring current plan backfills it.
		if plan_info is not None and len(self._tds) > 1:
			current = self._tds[-1]
			current["next_mpc_action_seq"].copy_(
				plan_info["action_seq"].unsqueeze(0)
			)
			current["next_mpc_mean"].copy_(plan_info["mean"].unsqueeze(0))
			current["next_mpc_std"].copy_(plan_info["std"].unsqueeze(0))
			current["next_mpc_version"].fill_(plan_info["planner_version"])
			current["next_mpc_valid"].fill_(True)
		return action

	def make_transition_td(self, obs, action, reward, terminated, done):
		td = self.to_td(obs, action, reward, terminated)
		# A final transition has no subsequent control-step MPC call and must
		# never be reanalyzed across the episode boundary (including timeouts).
		td["next_mpc_reanalyzable"].fill_(not done)
		return td
