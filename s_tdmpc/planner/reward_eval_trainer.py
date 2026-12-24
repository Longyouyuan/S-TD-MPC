"""Optional learned-reward evaluation diagnostics for State-Anchored planner."""

from __future__ import annotations

import numpy as np
import torch
from termcolor import colored

from common import math
from planner.trainer import PlannerConsistentOnlineTrainer


class RewardErrorPlannerOnlineTrainer(PlannerConsistentOnlineTrainer):
    """Add reward audits only when ``cfg.eval_reward_err`` is enabled."""

    _REWARD_ERROR_EPS = 1e-8

    def eval(self, policy_only=False):
        if not getattr(self.cfg, "eval_reward_err", False):
            return super().eval(policy_only=policy_only)

        ep_rewards, ep_predicted_rewards = [], []
        ep_successes, ep_lengths = [], []
        rewards, predicted_rewards = [], []
        original_mpc = self.agent.cfg.mpc
        if policy_only:
            self.agent.cfg.mpc = False
        try:
            for i in range(self.cfg.eval_episodes):
                obs, done = self.env.reset(), False
                ep_reward, ep_predicted_reward, t = 0.0, 0.0, 0
                record_video = self.cfg.save_video and not policy_only
                if record_video:
                    self.logger.video.init(self.env, enabled=(i == 0))
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.act(obs, t0=t == 0, eval_mode=True)
                    with torch.no_grad():
                        state = self.agent.model.encode(
                            obs.to(self.agent.device).unsqueeze(0)
                        )
                        features = self.agent.model.features(state)
                        reward_logits = self.agent.model.reward(
                            state,
                            action.to(self.agent.device).unsqueeze(0),
                            _features=features,
                        )
                        predicted_reward = float(
                            math.two_hot_inv(reward_logits, self.agent.cfg)
                            .reshape(-1)[0]
                            .detach()
                            .cpu()
                        )
                    next_obs, reward, done, info = self.env.step(action)
                    real_reward = float(reward.detach().cpu()) if isinstance(
                        reward, torch.Tensor
                    ) else float(reward)
                    rewards.append(real_reward)
                    predicted_rewards.append(predicted_reward)
                    ep_reward += real_reward
                    ep_predicted_reward += predicted_reward
                    obs = next_obs
                    t += 1
                    if record_video:
                        self.logger.video.record(self.env)
                ep_rewards.append(ep_reward)
                ep_predicted_rewards.append(ep_predicted_reward)
                ep_successes.append(float(info["success"]))
                ep_lengths.append(t)
                if record_video:
                    self.logger.video.save(self._step)
        finally:
            self.agent.cfg.mpc = original_mpc

        real = np.asarray(rewards, dtype=np.float64)
        predicted = np.asarray(predicted_rewards, dtype=np.float64)
        absolute_error = np.abs(predicted - real)
        real_scale = max(float(np.abs(real).sum()), self._REWARD_ERROR_EPS)
        real_episode_mean = float(np.mean(ep_rewards))
        predicted_episode_mean = float(np.mean(ep_predicted_rewards))
        episode_scale = max(abs(real_episode_mean), self._REWARD_ERROR_EPS)
        metrics = {
            "episode_reward": real_episode_mean,
            "episode_success": float(np.mean(ep_successes)),
            "episode_length": float(np.mean(ep_lengths)),
            "predicted_reward_mean": float(predicted.mean()),
            "environment_reward_mean": float(real.mean()),
            "reward_prediction_mae": float(absolute_error.mean()),
            "reward_prediction_relative_mae_pct": float(
                100.0 * absolute_error.sum() / real_scale
            ),
            "predicted_episode_reward": predicted_episode_mean,
            "reward_prediction_episode_relative_error_pct": float(
                100.0
                * abs(predicted_episode_mean - real_episode_mean)
                / episode_scale
            ),
        }
        mode = "policy-only" if policy_only else "MPC"
        print(colored(
            f"  reward audit ({mode}): "
            f"predicted={predicted_episode_mean:.4f} "
            f"real={real_episode_mean:.4f} "
            f"MAE={metrics['reward_prediction_mae']:.6f} "
            f"step_pct={metrics['reward_prediction_relative_mae_pct']:.3f}% "
            f"episode_pct={metrics['reward_prediction_episode_relative_error_pct']:.3f}%",
            "cyan",
        ))
        return metrics
