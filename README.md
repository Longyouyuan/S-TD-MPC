# Back to State: Explicit Physical State World Models for Continuous Control

Official implementation for the paper ["Back to State: Explicit Physical State World Models for Continuous Control"](https://arxiv.org/abs/2612.41525) by [Youyuan Long](https://www.iit.it/people-details/-/people/youyuan-long)<sup>1</sup>, [Gökhan Solak](https://hri.iit.it/our-staff-details/-/people/gokhan-solak)<sup>1</sup>, [Heng Zhang](https://alfredo-pearson.github.io/)<sup>2</sup> and [Arash Ajoudani](https://hri.iit.it/our-staff-details/-/people/arash-ajoudani)<sup>1</sup>. ICLR 2027.<br>
<sup>1</sup>Italian Institute of Technology, <sup>2</sup>Carnegie Mellon University

[[`Paper`](https://longyouyuan.github.io/back-to-state/paper.pdf)]
&nbsp;&nbsp;
[[`arXiv`](https://arxiv.org/abs/2612.41525)]
&nbsp;&nbsp;
[[`Project Page`](https://longyouyuan.github.io/back-to-state/)]
&nbsp;&nbsp;
[[`Video`](https://longyouyuan.github.io/back-to-state/#overview)]
&nbsp;&nbsp;
[[`BibTeX`](#citation)]

## Overview

<img align="right" src="assets/method.png" width="36%" alt="S-TD-MPC architecture. The blue path carries the physical state, and an encoder recomputes features at each step.">

At each step of an imagined trajectory, the dynamics model predicts a change in the physical state (blue path). An encoder computes features from each predicted state, and the dynamics, reward, policy and value networks use both. This keeps quantities such as joint angles and torso velocities available throughout the rollout, while the learned latent features provide additional nonlinear representation capacity.

During training, the critic bootstraps from actions selected by MPC, while the policy learns the planner's action distribution. The [reanalysis procedure](https://longyouyuan.github.io/back-to-state/paper.pdf#page=5) refreshes stale planner targets according to their age and the critic's local sensitivity to the action.

<br clear="right">

## Installation

S-TD-MPC has the same dependencies as [TD-MPC2](https://github.com/nicklashansen/tdmpc2), so its conda environment works here too. A copy is included in [docker/environment.yaml](docker/environment.yaml):

```bash
git clone https://github.com/Longyouyuan/S-TD-MPC.git
cd S-TD-MPC
conda env create -f docker/environment.yaml
conda activate tdmpc2
```

Alternatively, build the Docker image, adapted from TD-MPC2, and start a container from the repository root:

```bash
docker build -t s-tdmpc docker
docker run --rm -it --gpus all -v "$(pwd)":/s-tdmpc s-tdmpc
```

Then, inside the container, run `cd /s-tdmpc` before starting training. The dependencies are already installed in the base environment, and logs are written to the mounted repository.

Training needs Linux and an NVIDIA GPU. Docker also needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

## Training

```bash
python s_tdmpc/train.py task=dog-run seed=1
```

The default settings in [config.yaml](s_tdmpc/config.yaml) match Table 4 of the paper. `steps` counts agent steps, so the default of 2M equals 4M environment steps with an action repeat of 2. Dog-Run takes about 20 hours on one A100.

Evaluation returns and the final model are saved in `logs/<task>/<seed>/<exp_name>`. Add `enable_wandb=true` to log to [Weights & Biases](https://wandb.ai).

| Domain | Tasks in the paper |
|:--|:--|
| Dog | `dog-stand` `dog-walk` `dog-trot` `dog-run` |
| Humanoid | `humanoid-stand` `humanoid-walk` `humanoid-run` |
| Other | `acrobot-swingup` `fish-swim` `walker-run` `cheetah-run` |

## Continuous Control Results

We evaluate S-TD-MPC on seven high-dimensional Dog and Humanoid tasks from the DeepMind Control Suite. After four million environment steps, S-TD-MPC achieves an average return of 886.9 and the highest mean return on six of the seven tasks. BMPC performs best on Humanoid-Walk.

<p align="center"><img src="assets/table1.svg" width="100%" alt="Table 1 of the paper, with the final returns of TD-MPC2, BMPC, BOOM, MRS.Q and S-TD-MPC on seven tasks. S-TD-MPC is best on six tasks and has the highest average, 886.9 ± 7.2."></p>

H and D stand for Humanoid and Dog. Entries show mean ± standard deviation over three seeds. Bold marks the best result and light shading the second best.

<details>
<summary>Learning curves</summary>
<br>
<p align="center"><img src="assets/curves.png" width="100%" alt="Learning curves of the five methods on the seven tasks and their average."></p>
</details>

## Zero-Shot Task Transfer

We freeze a trained model and plan with the reward of another task. Over 12 transfers between Dog tasks, S-TD-MPC averages 701.8 and the [latent-decoder baseline](https://longyouyuan.github.io/back-to-state/paper.pdf#page=21) 533.9.

<p align="center"><img src="assets/transfer.webp" width="90%" alt="Stand to Walk: S-TD-MPC walks and the latent decoder falls over."><br><em>Example: transfer from Stand to Walk.</em></p>

## Deployment-Time Constraints

### Spatial constraints

We penalize planned trajectories that approach or cross the corridor boundary.

<p align="center"><img src="assets/corridor.webp" width="78%" alt="Dog-Trot in a sinusoidal corridor: without the constraint it leaves, with S-TD-MPC it follows the curve, and the latent decoder falls over."><br><em>Example: Dog-Trot in a sinusoidal corridor.</em></p>

### Joint-space constraints

We ask the neck to stay within ±8° of straight while running. The return falls by only 18%.

<p align="center"><img src="assets/neck.webp" width="52%" alt="Dog-Run with a bent neck, and with the neck kept straight."></p>

More clips are on the [project page](https://longyouyuan.github.io/back-to-state/#transfer).

## Citation

```bibtex
@inproceedings{long2027back,
  title     = {Back to State: Explicit Physical State World Models for Continuous Control},
  author    = {Long, Youyuan and Solak, Gökhan and Zhang, Heng and Ajoudani, Arash},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgments

This code builds on [TD-MPC2](https://github.com/nicklashansen/tdmpc2). We also thank the authors of [BMPC](https://github.com/wertyuilife2/bmpc), [BOOM](https://github.com/molumitu/BOOM_MBRL) and [MRS.Q](https://github.com/facebookresearch/MRSQ) for releasing their code. This work was supported by the Horizon Europe project TORNADO (GA 101189557).

## License

This project is released under the [MIT License](LICENSE).
