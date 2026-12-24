import os

os.environ["MUJOCO_GL"] = os.getenv("MUJOCO_GL", "egl")
os.environ["LAZY_LEGACY_OP"] = "0"
os.environ["TORCHDYNAMO_INLINE_INBUILT_NN_MODULES"] = "1"
os.environ.setdefault("TORCH_LOGS", "+recompiles")

import warnings

warnings.filterwarnings("ignore")

import hydra
import torch
from termcolor import colored

from common.logger import Logger
from common.parser import parse_cfg
from common.seed import set_seed
from envs import make_env
from planner.agent import PlannerConsistentStateAnchoredTDMPC2
from planner.buffer import (
	InteractionArchiveBuffer,
	PlannerBuffer,
)
from planner.config import apply_planner_consistent_defaults
from planner.reward_eval_trainer import RewardErrorPlannerOnlineTrainer

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


@hydra.main(config_name="config", config_path=".")
def train(cfg: dict):
	"""Train S-TD-MPC."""
	assert cfg.steps > 0, "Must train for at least 1 step."
	actual_cfg = apply_planner_consistent_defaults(parse_cfg(cfg))
	assert torch.cuda.is_available()
	set_seed(actual_cfg.seed)
	print(colored("Work dir:", "yellow", attrs=["bold"]), actual_cfg.work_dir)

	env = make_env(actual_cfg)
	agent = PlannerConsistentStateAnchoredTDMPC2(actual_cfg)
	print(colored(
		"MPPI budgets: "
		f"train={actual_cfg.train_num_samples} samples x "
		f"{actual_cfg.train_iteration} configured iterations "
		f"({agent.effective_train_iteration} effective), "
		f"eval={actual_cfg.eval_num_samples} samples x "
		f"{actual_cfg.eval_iteration} configured iterations "
		f"({agent.effective_eval_iteration} effective), "
		f"planning_horizon={agent.planning_horizon}, "
		f"no_terminal_policy={actual_cfg.no_terminal_policy}",
		"yellow",
		attrs=["bold"],
	))
	archive_buffer = InteractionArchiveBuffer(actual_cfg)
	trainer = RewardErrorPlannerOnlineTrainer(
		cfg=actual_cfg,
		env=env,
		agent=agent,
		buffer=PlannerBuffer(actual_cfg, archive_buffer=archive_buffer),
		logger=Logger(actual_cfg),
	)
	trainer.train()
	if len(trainer._tds) > 1:
		archive_buffer.add_episode(torch.cat(trainer._tds), truncated=True)
	archive_path = trainer.logger.model_dir / "interaction_archive_final.pt"
	archive_buffer.save(archive_path)
	print(colored(
		f"Interaction archive saved to: {archive_path}",
		"yellow",
		attrs=["bold"],
	))
	print("\nTraining completed successfully")


if __name__ == "__main__":
	train()
