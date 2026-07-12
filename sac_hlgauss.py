"""SAC continuous-control baseline with optional HL-Gauss critic loss.

Adapted from CleanRL's single-file sac_continuous_action.py:
https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py

The controlled experimental variable is --value-loss. The default SAC network
shape, optimizers, replay schedule, and hyperparameters follow CleanRL.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover
    SummaryWriter = None


RUNS_ROOT = Path("/root/autodl-tmp/runs")
LOG_STD_MAX = 2
LOG_STD_MIN = -5

SUGGESTED_VALUE_RANGES: dict[str, tuple[float, float]] = {
    "HalfCheetah-v4": (-200.0, 2000.0),
    "HalfCheetah-v5": (-200.0, 2000.0),
    "Walker2d-v4": (-100.0, 1500.0),
    "Walker2d-v5": (-100.0, 1500.0),
    "Ant-v4": (-200.0, 2000.0),
    "Ant-v5": (-200.0, 2000.0),
    "Hopper-v4": (-100.0, 1000.0),
    "Hopper-v5": (-100.0, 1000.0),
    "Humanoid-v4": (-200.0, 2000.0),
    "Humanoid-v5": (-200.0, 2000.0),
    "Swimmer-v4": (-20.0, 120.0),
    "Swimmer-v5": (-20.0, 120.0),
}


@dataclass
class Args:
    exp_name: str = "sac_hlgauss"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    capture_video: bool = False
    tensorboard: bool = False

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 1_000_000
    num_envs: int = 1
    buffer_size: int = int(1e6)
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    learning_starts: int = 5_000
    policy_lr: float = 3e-4
    q_lr: float = 1e-3
    policy_frequency: int = 2
    target_network_frequency: int = 1
    alpha: float = 0.2
    autotune: bool = True

    value_loss: str = "mse"
    num_bins: int = 151
    v_min: float | None = None
    v_max: float | None = None
    sigma_bin_ratio: float = 0.75

    output_dir: str = str(RUNS_ROOT)
    log_frequency: int = 100
    eval_episodes: int = 10


class ReplayBatch(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    next_observations: torch.Tensor
    rewards: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    def __init__(
        self,
        size: int,
        observation_space: gym.Space,
        action_space: gym.Space,
        device: torch.device,
        n_envs: int,
    ) -> None:
        self.size = int(size)
        self.device = device
        self.n_envs = int(n_envs)
        self.observations = np.zeros((self.size, *observation_space.shape), dtype=np.float32)
        self.next_observations = np.zeros((self.size, *observation_space.shape), dtype=np.float32)
        self.actions = np.zeros((self.size, *action_space.shape), dtype=np.float32)
        self.rewards = np.zeros((self.size,), dtype=np.float32)
        self.dones = np.zeros((self.size,), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
    ) -> None:
        for env_idx in range(self.n_envs):
            self.observations[self.pos] = obs[env_idx]
            self.next_observations[self.pos] = next_obs[env_idx]
            self.actions[self.pos] = actions[env_idx]
            self.rewards[self.pos] = rewards[env_idx]
            self.dones[self.pos] = dones[env_idx]
            self.pos = (self.pos + 1) % self.size
            self.full = self.full or self.pos == 0

    def sample(self, batch_size: int) -> ReplayBatch:
        upper = self.size if self.full else self.pos
        indices = np.random.randint(0, upper, size=batch_size)
        return ReplayBatch(
            observations=torch.as_tensor(self.observations[indices], dtype=torch.float32, device=self.device),
            actions=torch.as_tensor(self.actions[indices], dtype=torch.float32, device=self.device),
            next_observations=torch.as_tensor(
                self.next_observations[indices], dtype=torch.float32, device=self.device
            ),
            rewards=torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=self.device),
            dones=torch.as_tensor(self.dones[indices], dtype=torch.float32, device=self.device),
        )


def parse_args() -> Args:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=Args.exp_name)
    parser.add_argument("--seed", type=int, default=Args.seed)
    parser.add_argument("--torch-deterministic", action="store_true", default=Args.torch_deterministic)
    parser.add_argument("--no-torch-deterministic", dest="torch_deterministic", action="store_false")
    parser.add_argument("--cuda", action="store_true", default=Args.cuda)
    parser.add_argument("--no-cuda", dest="cuda", action="store_false")
    parser.add_argument("--capture-video", action="store_true", default=Args.capture_video)
    parser.add_argument("--tensorboard", action="store_true", default=Args.tensorboard)

    parser.add_argument("--env-id", type=str, default=Args.env_id)
    parser.add_argument("--total-timesteps", type=int, default=Args.total_timesteps)
    parser.add_argument("--num-envs", type=int, default=Args.num_envs)
    parser.add_argument("--buffer-size", type=int, default=Args.buffer_size)
    parser.add_argument("--gamma", type=float, default=Args.gamma)
    parser.add_argument("--tau", type=float, default=Args.tau)
    parser.add_argument("--batch-size", type=int, default=Args.batch_size)
    parser.add_argument("--learning-starts", type=int, default=Args.learning_starts)
    parser.add_argument("--policy-lr", type=float, default=Args.policy_lr)
    parser.add_argument("--q-lr", type=float, default=Args.q_lr)
    parser.add_argument("--policy-frequency", type=int, default=Args.policy_frequency)
    parser.add_argument("--target-network-frequency", type=int, default=Args.target_network_frequency)
    parser.add_argument("--alpha", type=float, default=Args.alpha)
    parser.add_argument("--autotune", action="store_true", default=Args.autotune)
    parser.add_argument("--no-autotune", dest="autotune", action="store_false")

    parser.add_argument("--value-loss", choices=["mse", "hlgauss", "twohot", "categorical_mse"], default=Args.value_loss)
    parser.add_argument("--num-bins", type=int, default=Args.num_bins)
    parser.add_argument("--v-min", type=float, default=Args.v_min)
    parser.add_argument("--v-max", type=float, default=Args.v_max)
    parser.add_argument("--sigma-bin-ratio", type=float, default=Args.sigma_bin_ratio)

    parser.add_argument("--output-dir", type=str, default=Args.output_dir)
    parser.add_argument("--log-frequency", type=int, default=Args.log_frequency)
    parser.add_argument("--eval-episodes", type=int, default=Args.eval_episodes)
    args = Args(**vars(parser.parse_args()))

    if args.v_min is None or args.v_max is None:
        args.v_min, args.v_max = SUGGESTED_VALUE_RANGES.get(args.env_id, (-10000.0, 10000.0))
    if args.v_min >= args.v_max:
        raise ValueError(f"--v-min must be smaller than --v-max, got {args.v_min} >= {args.v_max}")
    if args.num_bins < 2:
        raise ValueError("--num-bins must be at least 2")
    if args.num_envs != 1:
        raise ValueError("This controlled reproduction keeps CleanRL's single-env SAC default: --num-envs must be 1")
    return args


def make_env(env_id: str, seed: int, idx: int, capture_video: bool, run_name: str):
    def thunk():
        if capture_video and idx == 0:
            env = gym.make(env_id, render_mode="rgb_array")
            env = gym.wrappers.RecordVideo(env, str(RUNS_ROOT / "videos" / run_name))
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed + idx)
        env.observation_space.seed(seed + idx)
        return env

    return thunk


class SoftQNetwork(nn.Module):
    def __init__(self, env: gym.vector.VectorEnv, output_dim: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(
            int(np.array(env.single_observation_space.shape).prod()) + int(np.prod(env.single_action_space.shape)),
            256,
        )
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, output_dim)

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, a], 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class Actor(nn.Module):
    def __init__(self, env: gym.vector.VectorEnv):
        super().__init__()
        self.fc1 = nn.Linear(int(np.array(env.single_observation_space.shape).prod()), 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc_mean = nn.Linear(256, int(np.prod(env.single_action_space.shape)))
        self.fc_logstd = nn.Linear(256, int(np.prod(env.single_action_space.shape)))
        self.register_buffer(
            "action_scale",
            torch.tensor((env.single_action_space.high - env.single_action_space.low) / 2.0, dtype=torch.float32),
        )
        self.register_buffer(
            "action_bias",
            torch.tensor((env.single_action_space.high + env.single_action_space.low) / 2.0, dtype=torch.float32),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.tanh(log_std)
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (log_std + 1)
        return mean, log_std

    def get_action(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()
        y_t = torch.tanh(x_t)
        action = y_t * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean


def load_hl_gauss_module() -> ModuleType:
    path = Path(__file__).resolve().parent / ".autodl" / "hl_gauss.py"
    if not path.exists():
        raise FileNotFoundError(f"Expected verified HL-Gauss implementation at {path}")
    spec = importlib.util.spec_from_file_location("provided_hl_gauss", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_hl_loss(args: Args, device: torch.device) -> nn.Module:
    module = load_hl_gauss_module()
    loss = module.HLGaussLoss(
        v_min=float(args.v_min),
        v_max=float(args.v_max),
        num_bins=args.num_bins,
        sigma_to_bin_ratio=args.sigma_bin_ratio,
    )
    return loss.to(device)


def make_support(args: Args, device: torch.device) -> torch.Tensor:
    bin_width = (float(args.v_max) - float(args.v_min)) / float(args.num_bins)
    return torch.linspace(
        float(args.v_min) + 0.5 * bin_width,
        float(args.v_max) - 0.5 * bin_width,
        args.num_bins,
        device=device,
    )


def categorical_value(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    return (F.softmax(logits, dim=-1) * support.view(1, -1)).sum(dim=-1)


def twohot_probs(targets: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    targets = targets.view(-1)
    v_min = support[0]
    v_max = support[-1]
    clipped = targets.clamp(v_min.item(), v_max.item())
    scaled = (clipped - v_min) / (v_max - v_min) * (support.numel() - 1)
    lower = scaled.floor().long().clamp(0, support.numel() - 1)
    upper = scaled.ceil().long().clamp(0, support.numel() - 1)
    upper_weight = scaled - lower.float()
    lower_weight = 1.0 - upper_weight
    probs = torch.zeros((targets.shape[0], support.numel()), device=targets.device, dtype=targets.dtype)
    probs.scatter_add_(1, lower.unsqueeze(1), lower_weight.unsqueeze(1))
    probs.scatter_add_(1, upper.unsqueeze(1), upper_weight.unsqueeze(1))
    return probs


def cross_entropy_from_probs(logits: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    return -(probs * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


def critic_to_scalar(
    value_loss: str,
    logits_or_values: torch.Tensor,
    support: torch.Tensor,
    hl_loss: nn.Module | None,
) -> torch.Tensor:
    if value_loss == "mse":
        return logits_or_values.view(-1)
    if value_loss == "hlgauss":
        if hl_loss is None:
            raise RuntimeError("HL-Gauss conversion requested without HLGaussLoss")
        return hl_loss.logits_to_value(logits_or_values).view(-1)
    return categorical_value(logits_or_values, support).view(-1)


def critic_loss_for(
    value_loss: str,
    logits_or_values: torch.Tensor,
    targets: torch.Tensor,
    support: torch.Tensor,
    hl_loss: nn.Module | None,
) -> torch.Tensor:
    targets = targets.detach().view(-1)
    if value_loss == "mse":
        return F.mse_loss(logits_or_values.view(-1), targets)
    if value_loss == "hlgauss":
        if hl_loss is None:
            raise RuntimeError("HL-Gauss loss requested without HLGaussLoss")
        loss = hl_loss(logits_or_values, targets)
        return loss.mean() if loss.ndim > 0 else loss
    if value_loss == "twohot":
        return cross_entropy_from_probs(logits_or_values, twohot_probs(targets, support))
    if value_loss == "categorical_mse":
        return F.mse_loss(categorical_value(logits_or_values, support), targets)
    raise ValueError(f"Unknown value_loss: {value_loss}")


def td_out_of_support(targets: torch.Tensor, v_min: float, v_max: float) -> float:
    return ((targets < v_min) | (targets > v_max)).float().mean().item()


def safe_float(value: Any) -> float:
    return float(np.asarray(value, dtype=np.float64).squeeze())


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
    except Exception:
        return None


def package_versions() -> dict[str, str | None]:
    versions = {
        "python": ".".join(map(str, os.sys.version_info[:3])),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "numpy": np.__version__,
        "gymnasium": getattr(gym, "__version__", None),
        "git_commit": git_commit(),
    }
    try:
        import mujoco

        versions["mujoco"] = getattr(mujoco, "__version__", None)
    except Exception:
        versions["mujoco"] = None
    return versions


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def csv_row(args: Args, global_step: int, episodic_return: float | None, metrics: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "global_step": global_step,
        "env_id": args.env_id,
        "value_loss": args.value_loss,
        "seed": args.seed,
        "episodic_return": "" if episodic_return is None else episodic_return,
    }
    row.update({key: "" if value is None else value for key, value in metrics.items()})
    return row


def evaluate_policy(actor: Actor, args: Args, device: torch.device) -> list[float]:
    env = gym.make(args.env_id)
    env.action_space.seed(args.seed + 10_000)
    returns: list[float] = []
    for episode_idx in range(args.eval_episodes):
        obs, _ = env.reset(seed=args.seed + 10_000 + episode_idx)
        done = False
        total_reward = 0.0
        while not done:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                _, _, mean_action = actor.get_action(obs_tensor)
            action = mean_action.squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            done = bool(terminated or truncated)
        returns.append(total_reward)
    env.close()
    return returns


def maybe_episode_returns(infos: dict[str, Any]) -> list[tuple[float, float]]:
    episodes: list[tuple[float, float]] = []
    if "final_info" in infos:
        for info in infos["final_info"]:
            if info is None or "episode" not in info:
                continue
            episodes.append((safe_float(info["episode"]["r"]), safe_float(info["episode"]["l"])))
    elif "episode" in infos and "_episode" in infos:
        for idx, present in enumerate(infos["_episode"]):
            if present:
                episodes.append((safe_float(infos["episode"]["r"][idx]), safe_float(infos["episode"]["l"][idx])))
    return episodes


def main() -> None:
    args = parse_args()
    timestamp = int(time.time())
    safe_env = args.env_id.replace("/", "_")
    run_name = f"{safe_env}_{args.value_loss}_seed{args.seed}_{timestamp}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / f"{safe_env}_{args.value_loss}_{args.seed}.csv"
    checkpoint_path = run_dir / "checkpoint.pt"
    summary_path = run_dir / "summary.json"
    config_path = run_dir / "config.json"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(args.torch_deterministic, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    write_json(
        config_path,
        {
            "args": asdict(args),
            "versions": package_versions(),
            "cleanrl_source": "https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py",
            "outputs": {"csv": str(csv_path), "checkpoint": str(checkpoint_path), "summary": str(summary_path)},
        },
    )

    writer = None
    if args.tensorboard:
        if SummaryWriter is None:
            raise RuntimeError("TensorBoard logging requested, but torch.utils.tensorboard is unavailable")
        writer = SummaryWriter(str(run_dir / "tb"))
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % "\n".join(f"|{key}|{value}|" for key, value in asdict(args).items()),
        )

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"
    envs.single_action_space.seed(args.seed)

    critic_output_dim = 1 if args.value_loss == "mse" else args.num_bins
    hl_loss = make_hl_loss(args, device) if args.value_loss == "hlgauss" else None
    support = hl_loss.centers if hl_loss is not None and hasattr(hl_loss, "centers") else make_support(args, device)

    actor = Actor(envs).to(device)
    qf1 = SoftQNetwork(envs, critic_output_dim).to(device)
    qf2 = SoftQNetwork(envs, critic_output_dim).to(device)
    qf1_target = SoftQNetwork(envs, critic_output_dim).to(device)
    qf2_target = SoftQNetwork(envs, critic_output_dim).to(device)
    qf1_target.load_state_dict(qf1.state_dict())
    qf2_target.load_state_dict(qf2.state_dict())

    q_optimizer = optim.Adam(list(qf1.parameters()) + list(qf2.parameters()), lr=args.q_lr)
    actor_optimizer = optim.Adam(list(actor.parameters()), lr=args.policy_lr)

    if args.autotune:
        target_entropy = -torch.prod(torch.Tensor(envs.single_action_space.shape).to(device)).item()
        log_alpha = torch.zeros(1, requires_grad=True, device=device)
        alpha = log_alpha.exp().item()
        a_optimizer = optim.Adam([log_alpha], lr=args.q_lr)
    else:
        target_entropy = None
        log_alpha = None
        alpha = args.alpha
        a_optimizer = None

    rb = ReplayBuffer(args.buffer_size, envs.single_observation_space, envs.single_action_space, device, args.num_envs)
    obs, _ = envs.reset(seed=args.seed)
    start_time = time.time()
    last_metrics: dict[str, Any] = {
        "critic_loss": None,
        "mean_Q": None,
        "td_target_min": None,
        "td_target_max": None,
        "td_out_of_support_ratio": None,
        "actor_loss": None,
        "alpha": alpha,
        "sps": None,
    }
    td_out_ratios: list[float] = []

    fieldnames = [
        "global_step",
        "env_id",
        "value_loss",
        "seed",
        "episodic_return",
        "critic_loss",
        "mean_Q",
        "td_target_min",
        "td_target_max",
        "td_out_of_support_ratio",
        "actor_loss",
        "alpha",
        "sps",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        for global_step in range(args.total_timesteps):
            if global_step < args.learning_starts:
                actions = np.array([envs.single_action_space.sample() for _ in range(envs.num_envs)])
            else:
                with torch.no_grad():
                    actions, _, _ = actor.get_action(torch.as_tensor(obs, dtype=torch.float32, device=device))
                actions = actions.cpu().numpy()

            next_obs, rewards, terminations, truncations, infos = envs.step(actions)

            for episodic_return, episodic_length in maybe_episode_returns(infos):
                print(f"global_step={global_step}, episodic_return={episodic_return:.3f}")
                csv_writer.writerow(csv_row(args, global_step, episodic_return, last_metrics))
                csv_file.flush()
                if writer is not None:
                    writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                    writer.add_scalar("charts/episodic_length", episodic_length, global_step)

            real_next_obs = next_obs.copy()
            if np.any(truncations) and "final_observation" in infos:
                for idx, truncated in enumerate(truncations):
                    if truncated and infos["final_observation"][idx] is not None:
                        real_next_obs[idx] = infos["final_observation"][idx]
            rb.add(obs, real_next_obs, actions, rewards, terminations)
            obs = next_obs

            if global_step > args.learning_starts:
                data = rb.sample(args.batch_size)
                with torch.no_grad():
                    next_state_actions, next_state_log_pi, _ = actor.get_action(data.next_observations)
                    qf1_next_target_raw = qf1_target(data.next_observations, next_state_actions)
                    qf2_next_target_raw = qf2_target(data.next_observations, next_state_actions)
                    qf1_next_target = critic_to_scalar(args.value_loss, qf1_next_target_raw, support, hl_loss)
                    qf2_next_target = critic_to_scalar(args.value_loss, qf2_next_target_raw, support, hl_loss)
                    min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - alpha * next_state_log_pi.view(-1)
                    next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * args.gamma * min_qf_next_target

                qf1_raw = qf1(data.observations, data.actions)
                qf2_raw = qf2(data.observations, data.actions)
                qf1_values = critic_to_scalar(args.value_loss, qf1_raw, support, hl_loss)
                qf2_values = critic_to_scalar(args.value_loss, qf2_raw, support, hl_loss)
                qf1_loss = critic_loss_for(args.value_loss, qf1_raw, next_q_value, support, hl_loss)
                qf2_loss = critic_loss_for(args.value_loss, qf2_raw, next_q_value, support, hl_loss)
                qf_loss = qf1_loss + qf2_loss

                q_optimizer.zero_grad()
                qf_loss.backward()
                q_optimizer.step()

                actor_loss: torch.Tensor | None = None
                alpha_loss: torch.Tensor | None = None
                if global_step % args.policy_frequency == 0:
                    for _ in range(args.policy_frequency):
                        pi, log_pi, _ = actor.get_action(data.observations)
                        qf1_pi_raw = qf1(data.observations, pi)
                        qf2_pi_raw = qf2(data.observations, pi)
                        qf1_pi = critic_to_scalar(args.value_loss, qf1_pi_raw, support, hl_loss)
                        qf2_pi = critic_to_scalar(args.value_loss, qf2_pi_raw, support, hl_loss)
                        min_qf_pi = torch.min(qf1_pi, qf2_pi).view(-1, 1)
                        actor_loss = ((alpha * log_pi) - min_qf_pi).mean()

                        actor_optimizer.zero_grad()
                        actor_loss.backward()
                        actor_optimizer.step()

                        if args.autotune:
                            assert log_alpha is not None and a_optimizer is not None and target_entropy is not None
                            with torch.no_grad():
                                _, log_pi, _ = actor.get_action(data.observations)
                            alpha_loss = (-log_alpha.exp() * (log_pi + target_entropy)).mean()

                            a_optimizer.zero_grad()
                            alpha_loss.backward()
                            a_optimizer.step()
                            alpha = log_alpha.exp().item()

                if global_step % args.target_network_frequency == 0:
                    for param, target_param in zip(qf1.parameters(), qf1_target.parameters()):
                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)
                    for param, target_param in zip(qf2.parameters(), qf2_target.parameters()):
                        target_param.data.copy_(args.tau * param.data + (1 - args.tau) * target_param.data)

                out_ratio = td_out_of_support(next_q_value, float(args.v_min), float(args.v_max))
                td_out_ratios.append(out_ratio)
                mean_q = 0.5 * (qf1_values.mean().item() + qf2_values.mean().item())
                sps = int(global_step / max(time.time() - start_time, 1e-6))
                last_metrics = {
                    "critic_loss": qf_loss.item() / 2.0,
                    "mean_Q": mean_q,
                    "td_target_min": next_q_value.min().item(),
                    "td_target_max": next_q_value.max().item(),
                    "td_out_of_support_ratio": out_ratio,
                    "actor_loss": None if actor_loss is None else actor_loss.item(),
                    "alpha": alpha,
                    "sps": sps,
                }

                if global_step % args.log_frequency == 0:
                    csv_writer.writerow(csv_row(args, global_step, None, last_metrics))
                    csv_file.flush()
                    if writer is not None:
                        writer.add_scalar("losses/qf1_values", qf1_values.mean().item(), global_step)
                        writer.add_scalar("losses/qf2_values", qf2_values.mean().item(), global_step)
                        writer.add_scalar("losses/qf1_loss", qf1_loss.item(), global_step)
                        writer.add_scalar("losses/qf2_loss", qf2_loss.item(), global_step)
                        writer.add_scalar("losses/qf_loss", qf_loss.item() / 2.0, global_step)
                        if actor_loss is not None:
                            writer.add_scalar("losses/actor_loss", actor_loss.item(), global_step)
                        writer.add_scalar("losses/alpha", alpha, global_step)
                        writer.add_scalar("losses/td_out_of_support_ratio", out_ratio, global_step)
                        writer.add_scalar("charts/SPS", sps, global_step)
                        if alpha_loss is not None:
                            writer.add_scalar("losses/alpha_loss", alpha_loss.item(), global_step)
                    if out_ratio > 0.05:
                        print(
                            f"warning: {out_ratio:.1%} TD targets outside [{args.v_min}, {args.v_max}] "
                            f"at step {global_step}; consider widening support"
                        )

    eval_returns = evaluate_policy(actor, args, device)
    final_eval_mean = float(np.mean(eval_returns))
    final_eval_std = float(np.std(eval_returns))
    torch.save(
        {
            "actor": actor.state_dict(),
            "qf1": qf1.state_dict(),
            "qf2": qf2.state_dict(),
            "qf1_target": qf1_target.state_dict(),
            "qf2_target": qf2_target.state_dict(),
            "args": asdict(args),
            "support": support.detach().cpu(),
            "final_eval_returns": eval_returns,
        },
        checkpoint_path,
    )
    write_json(
        summary_path,
        {
            "env_id": args.env_id,
            "value_loss": args.value_loss,
            "seed": args.seed,
            "final_eval_returns": eval_returns,
            "final_eval_mean": final_eval_mean,
            "final_eval_std": final_eval_std,
            "last_metrics": last_metrics,
            "mean_td_out_of_support_ratio": float(np.mean(td_out_ratios)) if td_out_ratios else None,
            "csv": str(csv_path),
            "checkpoint": str(checkpoint_path),
        },
    )
    if writer is not None:
        writer.add_scalar("eval/final_return_mean", final_eval_mean, args.total_timesteps)
        writer.close()
    envs.close()
    print(f"final_eval_mean={final_eval_mean:.3f}, final_eval_std={final_eval_std:.3f}")
    print(f"wrote run directory: {run_dir}")


if __name__ == "__main__":
    main()
