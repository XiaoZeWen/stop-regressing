# SAC + HL-Gauss Continuous Control

This is a controlled reproduction scaffold for the continuous-control version of the core claim in "Stop Regressing: Training Value Functions via Classification for Scalable Deep RL". The training script is adapted from CleanRL's single-file `sac_continuous_action.py`; the only intended experimental switch is the critic value loss selected by `--value-loss`.

## Install

```bash
cd /root/autodl-tmp
apt-get update && apt-get install -y libegl1 libgles2
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export MUJOCO_GL=egl
```

The requirements target Python 3.12, PyTorch 2.8 with CUDA 12.8 wheels, modern `mujoco`, and Gymnasium MuJoCo environments. They do not use `mujoco-py`.
On this AutoDL image, installing `libegl1`/`libgles2` is needed so `MUJOCO_GL=egl` can import MuJoCo successfully.

## Verify HL-Gauss

The verified implementation is kept at `.autodl/hl_gauss.py`. The top-level `hl_gauss.py` only launches that file's self-test:

```bash
python hl_gauss.py
```

## Single Experiments

MSE baseline:

```bash
python sac_hlgauss.py --env-id HalfCheetah-v4 --value-loss mse --seed 1 --total-timesteps 10000
```

HL-Gauss:

```bash
python sac_hlgauss.py --env-id HalfCheetah-v4 --value-loss hlgauss --seed 1 --total-timesteps 10000
```

Ablations:

```bash
python sac_hlgauss.py --env-id HalfCheetah-v4 --value-loss twohot --seed 1
python sac_hlgauss.py --env-id HalfCheetah-v4 --value-loss categorical_mse --seed 1
```

For a new environment, first run a short `mse` job and inspect `td_target_min`, `td_target_max`, and `td_out_of_support_ratio` in the CSV. Widen `--v-min/--v-max` if a nontrivial fraction of TD targets leaves the support.

The default categorical head uses `--num-bins 151`. Suggested default supports are built in for `HalfCheetah-v4/v5`, `Walker2d-v4/v5`, `Ant-v4/v5`, `Hopper-v4/v5`, `Humanoid-v4/v5`, and `Swimmer-v4/v5`; they are sized around discounted-return Q values, not raw undiscounted episode returns.

## Sweep

Serial sweep over 3 environments x 2 losses x 5 seeds:

```bash
TIMESTEPS=1000000 bash run_sweep.sh
```

## Plot

```bash
python plot.py --runs-dir /root/autodl-tmp/runs
```

This creates per-environment learning curves with multi-seed IQM-style aggregation and bootstrap confidence intervals, then writes `/root/autodl-tmp/runs/plots/final_performance.csv`.

## Outputs

Every run writes to `/root/autodl-tmp/runs/{env}_{value_loss}_seed{seed}_{timestamp}/`:

- `{env}_{value_loss}_{seed}.csv`: `global_step`, `episodic_return`, `critic_loss`, `mean_Q`, TD-target range, out-of-support ratio, alpha, and SPS.
- `config.json`: full CLI config, package versions, torch/CUDA versions, and git commit when available.
- `checkpoint.pt`: actor, critics, target critics, support, args, and final deterministic evaluation returns.
- `summary.json`: final deterministic evaluation metrics and final training metrics.

## Value-Loss Modes

- `mse`: original scalar critic head plus MSE.
- `hlgauss`: categorical critic head plus the provided `HLGaussLoss` cross entropy.
- `twohot`: categorical critic head plus two-hot soft-label cross entropy.
- `categorical_mse`: categorical critic head decoded to scalar Q, then trained with MSE.
