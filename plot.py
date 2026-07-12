"""Aggregate SAC CSV logs and plot MSE vs HL-Gauss learning curves."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("/root/autodl-tmp/runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("/root/autodl-tmp/runs/plots"))
    parser.add_argument("--num-points", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def iqm(values: np.ndarray, axis: int = 0) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape[axis] < 4:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            return np.nanmean(values, axis=axis)
    sorted_values = np.sort(values, axis=axis)
    lo = values.shape[axis] // 4
    hi = values.shape[axis] - lo
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        return np.nanmean(np.take(sorted_values, indices=range(lo, hi), axis=axis), axis=axis)


def interpolate_run(df: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    curve = df.dropna(subset=["episodic_return"]).sort_values("global_step")
    if curve.empty:
        return np.full_like(grid, np.nan, dtype=np.float64)
    steps = curve["global_step"].to_numpy(dtype=np.float64)
    returns = curve["episodic_return"].to_numpy(dtype=np.float64)
    unique_steps, unique_idx = np.unique(steps, return_index=True)
    returns = returns[unique_idx]
    interpolated = np.interp(grid, unique_steps, returns)
    interpolated[grid < unique_steps[0]] = np.nan
    return interpolated


def bootstrap_iqm(curves: np.ndarray, n_bootstrap: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    point = iqm(curves, axis=0)
    if curves.shape[0] <= 1 or n_bootstrap <= 0:
        return point, point, point
    samples = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, curves.shape[0], size=curves.shape[0])
        samples.append(iqm(curves[idx], axis=0))
    boot = np.stack(samples, axis=0)
    return point, np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)


def load_csvs(runs_dir: Path) -> pd.DataFrame:
    frames = []
    for csv_path in runs_dir.glob("**/*.csv"):
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue
        required = {"global_step", "env_id", "value_loss", "seed", "episodic_return"}
        if required.issubset(df.columns):
            df["source_csv"] = str(csv_path)
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No SAC CSV logs found under {runs_dir}")
    data = pd.concat(frames, ignore_index=True)
    data["episodic_return"] = pd.to_numeric(data["episodic_return"], errors="coerce")
    data["global_step"] = pd.to_numeric(data["global_step"], errors="coerce")
    data["seed"] = pd.to_numeric(data["seed"], errors="coerce")
    return data.dropna(subset=["global_step", "seed"])


def load_summaries(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for path in runs_dir.glob("**/summary.json"):
        try:
            with path.open("r", encoding="utf-8") as f:
                rows.append(json.load(f))
        except Exception:
            continue
    return pd.DataFrame(rows)


def final_table(data: pd.DataFrame, summaries: pd.DataFrame) -> pd.DataFrame:
    if not summaries.empty and {"env_id", "value_loss", "seed", "final_eval_mean"}.issubset(summaries.columns):
        grouped = summaries.groupby(["env_id", "value_loss"])["final_eval_mean"]
        table = grouped.agg(["mean", "std", "count"]).reset_index()
        table = table.rename(columns={"mean": "final_eval_mean", "std": "final_eval_std", "count": "n"})
        metric = "final_eval_mean"
    else:
        last = (
            data.dropna(subset=["episodic_return"])
            .sort_values("global_step")
            .groupby(["env_id", "value_loss", "seed"], as_index=False)
            .tail(1)
        )
        grouped = last.groupby(["env_id", "value_loss"])["episodic_return"]
        table = grouped.agg(["mean", "std", "count"]).reset_index()
        table = table.rename(columns={"mean": "last_train_return_mean", "std": "last_train_return_std", "count": "n"})
        metric = "last_train_return_mean"

    rows = []
    for env_id in sorted(table["env_id"].unique()):
        env_table = table[table["env_id"] == env_id].copy()
        mse = env_table.loc[env_table["value_loss"] == "mse", metric]
        hl = env_table.loc[env_table["value_loss"] == "hlgauss", metric]
        improvement = np.nan
        if not mse.empty and not hl.empty and float(mse.iloc[0]) != 0.0:
            improvement = (float(hl.iloc[0]) - float(mse.iloc[0])) / abs(float(mse.iloc[0])) * 100.0
        for _, row in env_table.iterrows():
            payload = row.to_dict()
            payload["hlgauss_vs_mse_pct"] = improvement if row["value_loss"] == "hlgauss" else np.nan
            rows.append(payload)
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_csvs(args.runs_dir)
    summaries = load_summaries(args.runs_dir)

    for env_id, env_df in data.groupby("env_id"):
        max_step = int(env_df["global_step"].max())
        grid = np.linspace(0, max_step, args.num_points)
        fig, ax = plt.subplots(figsize=(8, 5))
        for value_loss, loss_df in env_df.groupby("value_loss"):
            curves = []
            for _, run_df in loss_df.groupby(["seed", "source_csv"]):
                curve = interpolate_run(run_df, grid)
                if not np.isnan(curve).all():
                    curves.append(curve)
            if not curves:
                continue
            curve_array = np.stack(curves, axis=0)
            point, lo, hi = bootstrap_iqm(curve_array, args.bootstrap, rng)
            ax.plot(grid, point, label=f"{value_loss} IQM (n={curve_array.shape[0]})")
            ax.fill_between(grid, lo, hi, alpha=0.2)

        ax.set_title(env_id)
        ax.set_xlabel("global_step")
        ax.set_ylabel("episodic_return")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.output_dir / f"{env_id}_learning_curve.png", dpi=180)
        plt.close(fig)

    table = final_table(data, summaries)
    table_path = args.output_dir / "final_performance.csv"
    table.to_csv(table_path, index=False)
    with pd.option_context("display.max_columns", None, "display.width", 160):
        print(table.sort_values(["env_id", "value_loss"]).to_string(index=False))
    print(f"wrote plots and table to {args.output_dir}")


if __name__ == "__main__":
    main()
