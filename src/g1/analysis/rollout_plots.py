"""Run a trained G1 policy and save plots of its reward terms and torso velocity.

The policy runs exactly as with ``isaaclab play`` (same options, same checkpoint lookup), but for a
fixed number of steps. At every step it records, for one environment:

* every reward term of the reward manager, weighted and multiplied by the step time, so the
  terms add up to the reward the agent receives at that step;
* the Cartesian (operational-space) velocity of the torso body: linear and angular, both in the
  world frame and in the torso's own frame.

Usage, inside the g1 container from the project folder:

    isaaclab -p -m g1.analysis.rollout_plots --task IsaacTutorial-Attention-Contact-G1 \\
        --num_envs 1 --headless --steps 1000

Options of ``isaaclab play`` work too, e.g. ``--checkpoint logs/rsl_rl/<experiment>/<run>/model_500.pt``.
Without ``--checkpoint`` the latest checkpoint of the latest run is used.

Extra options:
    --steps N          number of policy steps to record (default 1000)
    --env_index I      which environment to record (default 0)
    --body NAME        body to track (default torso_link)
    --output_dir DIR   where to save (default <run folder>/analysis/<checkpoint name>/)

Saved files: ``rewards.png``, ``torso_velocity.png`` and ``rollout.csv`` with all recorded values.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import logging
import os
import sys

import torch

import g1  # noqa: F401  (registers the G1 tasks with gymnasium)

logger = logging.getLogger(__name__)


##
# Command line
##


def _parse_own_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Read this script's options; everything else is passed to Isaac Lab's play parser."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--steps", type=int, default=1000, help="Number of policy steps to record.")
    parser.add_argument("--env_index", type=int, default=0, help="Index of the environment to record.")
    parser.add_argument("--body", type=str, default="torso_link", help="Name of the body whose velocity is plotted.")
    parser.add_argument("--output_dir", type=str, default=None, help="Folder for the plots and CSV.")
    return parser.parse_known_args(argv)


##
# Recording
##


class RolloutRecorder:
    """Collects reward terms and body velocities of one environment, one step at a time."""

    def __init__(self, env, body_name: str, env_index: int) -> None:
        self.env = env.unwrapped
        self.env_index = env_index
        self.dt = self.env.step_dt
        self.robot = self.env.scene["robot"]
        body_ids, body_names = self.robot.find_bodies(body_name)
        if len(body_ids) != 1:
            raise ValueError(f"Body name '{body_name}' matched {body_names}; it must match exactly one body.")
        self.body_id = body_ids[0]
        self.body_name = body_names[0]
        self.reward_terms = list(self.env.reward_manager.active_terms)

        self.time: list[float] = []
        self.rewards: dict[str, list[float]] = {name: [] for name in self.reward_terms}
        self.total_reward: list[float] = []
        self.resets: list[float] = []
        # velocity name -> list of [x, y, z]
        self.velocity: dict[str, list[list[float]]] = {
            "lin_vel_world": [],
            "lin_vel_body": [],
            "ang_vel_world": [],
            "ang_vel_body": [],
        }

    def record(self, step: int, reward: torch.Tensor, done: torch.Tensor) -> None:
        """Store the values of the step that was just simulated."""
        from isaaclab.utils.math import quat_apply_inverse

        i = self.env_index
        t = (step + 1) * self.dt
        self.time.append(t)

        # Reward terms: the manager stores weight * term; the agent receives the sum times dt.
        for name, values in self.env.reward_manager.get_active_iterable_terms(i):
            self.rewards[name].append(values[0] * self.dt)
        self.total_reward.append(float(reward[i]))
        if bool(done[i]):
            self.resets.append(t)

        # Body velocity in the world frame, and rotated into the body's own frame.
        data = self.robot.data
        quat = data.body_link_quat_w.torch[i, self.body_id].unsqueeze(0)
        lin_w = data.body_link_lin_vel_w.torch[i, self.body_id].unsqueeze(0)
        ang_w = data.body_link_ang_vel_w.torch[i, self.body_id].unsqueeze(0)
        self.velocity["lin_vel_world"].append(lin_w[0].tolist())
        self.velocity["ang_vel_world"].append(ang_w[0].tolist())
        self.velocity["lin_vel_body"].append(quat_apply_inverse(quat, lin_w)[0].tolist())
        self.velocity["ang_vel_body"].append(quat_apply_inverse(quat, ang_w)[0].tolist())

    def as_columns(self) -> dict[str, list[float]]:
        """All recorded values as named columns of equal length."""
        columns: dict[str, list[float]] = {"time_s": self.time}
        for name in self.reward_terms:
            columns[f"reward/{name}"] = self.rewards[name]
        columns["reward/total"] = self.total_reward
        for key, rows in self.velocity.items():
            for axis, values in zip("xyz", zip(*rows)):
                columns[f"{self.body_name}/{key}_{axis}"] = list(values)
        resets = set(self.resets)
        columns["episode_reset"] = [1.0 if t in resets else 0.0 for t in self.time]
        return columns


##
# Saving
##


def save_csv(columns: dict[str, list[float]], path: str) -> None:
    """Write the recorded columns to a CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(columns))
        writer.writerows(zip(*columns.values()))


def save_plots(columns: dict[str, list[float]], body_name: str, output_dir: str, title: str = "") -> list[str]:
    """Save ``rewards.png`` and ``torso_velocity.png`` from the recorded columns."""
    import matplotlib

    matplotlib.use("Agg")  # no window needed: works headless and inside the container
    import matplotlib.pyplot as plt

    time = columns["time_s"]
    resets = [t for t, r in zip(time, columns["episode_reset"]) if r > 0.5]
    paths = []

    def mark_resets(ax) -> None:
        for t in resets:
            ax.axvline(t, color="0.6", linestyle=":", linewidth=1)

    # --- reward terms: one panel per term, plus the total
    reward_keys = [k for k in columns if k.startswith("reward/")]
    ncols = 3
    nrows = -(-len(reward_keys) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 2.6 * nrows), sharex=True, squeeze=False)
    for ax, key in zip(axes.flat, reward_keys):
        ax.plot(time, columns[key], linewidth=1.2, color="black" if key == "reward/total" else "#1f77b4")
        ax.set_title(key.removeprefix("reward/"), fontsize=10)
        ax.axhline(0.0, color="0.85", linewidth=0.8)
        mark_resets(ax)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(reward_keys) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(f"Reward terms per step (weight x term x dt){title}", fontsize=12)
    fig.tight_layout()
    path = os.path.join(output_dir, "rewards.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    # --- body velocity: linear / angular x world / body frame
    panels = [
        ("lin_vel_world", "Linear velocity, world frame", "m/s"),
        ("lin_vel_body", f"Linear velocity, {body_name} frame", "m/s"),
        ("ang_vel_world", "Angular velocity, world frame", "rad/s"),
        ("ang_vel_body", f"Angular velocity, {body_name} frame", "rad/s"),
    ]
    colors = {"x": "#d62728", "y": "#2ca02c", "z": "#1f77b4"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, (key, label, unit) in zip(axes.flat, panels):
        for axis in "xyz":
            ax.plot(time, columns[f"{body_name}/{key}_{axis}"], label=axis, color=colors[axis], linewidth=1.2)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel(unit)
        ax.axhline(0.0, color="0.85", linewidth=0.8)
        mark_resets(ax)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    fig.suptitle(f"{body_name} velocity in operational space{title}", fontsize=12)
    fig.tight_layout()
    path = os.path.join(output_dir, "torso_velocity.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths.append(path)

    return paths


##
# Main
##


def run(argv: list[str]) -> None:
    """Load the policy, record a rollout and save the plots."""
    own_args, play_argv = _parse_own_args(argv)

    # Reuse Isaac Lab's play backend for argument parsing, checkpoint lookup and simulator launch.
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab.app import launch_simulation
    from isaaclab.utils import to_dict

    from isaaclab_tasks.utils import resolve_task_config

    from isaaclab_rl.entrypoints.backends import play_rsl_rl as play
    from isaaclab_rl.entrypoints.common import apply_env_overrides, close_env, create_isaaclab_env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    args_cli = play._parse_args(play_argv)
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent, play_mode=not args_cli.train_env_cfg)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        agent_cfg = play.cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
        apply_env_overrides(args_cli, env_cfg)
        env_cfg.seed = agent_cfg.seed

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        checkpoint = play._resolve_checkpoint(args_cli, agent_cfg, env_cfg, log_root_path)
        if checkpoint is None:
            raise FileNotFoundError(f"No checkpoint found under {log_root_path}")
        logger.info(f"Recording rollout of checkpoint: {checkpoint}")

        # The next command, is equivalent to ManagerBasedRlEnv(env_cfg). THe operation is equivalent to:
            # env = gym.make(task, cfg=env_cfg)
        env = create_isaaclab_env(args_cli.task, env_cfg, args_cli)
        cleanup.callback(lambda: close_env(env))
        # Put the env into the wrapper in order to make it usable by OnPolicyRunner of rsl-rl. This provide methods like get_obs and other used by rsl-rl
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        if not 0 <= own_args.env_index < env.num_envs:
            raise ValueError(f"--env_index {own_args.env_index} is out of range for {env.num_envs} environments.")

        runner = OnPolicyRunner(env, to_dict(agent_cfg), log_dir=None, device=agent_cfg.device)
        runner.load(checkpoint)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        recorder = RolloutRecorder(env, own_args.body, own_args.env_index)
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(own_args.steps):
                obs, reward, dones, _ = env.step(policy(obs))
                policy.reset(dones)
                recorder.record(step, reward, dones)

        checkpoint_name = os.path.splitext(os.path.basename(checkpoint))[0]
        output_dir = own_args.output_dir or os.path.join(os.path.dirname(checkpoint), "analysis", checkpoint_name)
        os.makedirs(output_dir, exist_ok=True)
        columns = recorder.as_columns()
        save_csv(columns, os.path.join(output_dir, "rollout.csv"))
        paths = save_plots(columns, recorder.body_name, output_dir, title=f" - {checkpoint_name}")
        print(f"[g1.analysis] Saved {', '.join(paths)} and rollout.csv in {output_dir}")


if __name__ == "__main__":
    run(sys.argv[1:])
