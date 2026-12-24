from collections import defaultdict

import gymnasium as gym
import numpy as np


class HumanoidBenchWrapper(gym.Wrapper):
	"""Adapt HumanoidBench's Gymnasium API to the TD-MPC2 environment API."""

	def __init__(self, env):
		super().__init__(env)
		self.max_episode_steps = env.spec.max_episode_steps
		self.observation_space = gym.spaces.Box(
			low=-np.inf,
			high=np.inf,
			shape=env.observation_space.shape,
			dtype=np.float32,
		)

	def reset(self, **kwargs):
		obs, _ = self.env.reset(**kwargs)
		return np.asarray(obs, dtype=np.float32)

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action.copy())
		info = defaultdict(float, info)
		info["terminated"] = bool(terminated)
		info["truncated"] = bool(truncated)
		done = terminated or truncated
		return np.asarray(obs, dtype=np.float32), reward, done, info

	def render(self, *args, **kwargs):
		return self.env.render(*args, **kwargs)


def make_env(cfg):
	"""Create a BOOM HumanoidBench environment."""
	if not cfg.task.startswith("humanoid_"):
		raise ValueError("Unknown HumanoidBench task:", cfg.task)

	try:
		import humanoid_bench  # noqa: F401 - import registers Gymnasium envs
	except ModuleNotFoundError as exc:
		raise ValueError(
			"HumanoidBench is unavailable; add BOOM_MBRL to PYTHONPATH."
		) from exc

	env_id = cfg.task.removeprefix("humanoid_")
	env = gym.make(env_id)
	return HumanoidBenchWrapper(env)
