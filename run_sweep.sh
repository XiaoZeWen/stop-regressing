#!/usr/bin/env bash
set -euo pipefail

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

TIMESTEPS="${TIMESTEPS:-1000000}"
PARALLEL="${PARALLEL:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-/root/autodl-tmp/runs/full_sweep_1m}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
NUM_POINTS="${NUM_POINTS:-200}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

run_one() {
  local env_id="$1"
  local value_loss="$2"
  local seed="$3"
  local tag="${env_id}_${value_loss}_seed${seed}"
  local log_path="${LOG_DIR}/${tag}.log"

  if find "${OUTPUT_DIR}" -maxdepth 1 -type d -name "${tag}_*" \
      -exec test -f "{}/summary.json" ";" -print -quit | grep -q .; then
    echo "=== SKIP existing ${tag} ==="
    return 0
  fi

  echo "=== START ${tag} timesteps=${TIMESTEPS} $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  python sac_hlgauss.py \
    --env-id "${env_id}" \
    --value-loss "${value_loss}" \
    --seed "${seed}" \
    --total-timesteps "${TIMESTEPS}" \
    --output-dir "${OUTPUT_DIR}" \
    > "${log_path}" 2>&1
  echo "=== DONE ${tag} $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
}

export -f run_one
export TIMESTEPS OUTPUT_DIR LOG_DIR

MANIFEST="${OUTPUT_DIR}/manifest.tsv"
: > "${MANIFEST}"

# Main comparison: 3 envs x {mse, hlgauss} x 5 seeds.
for env_id in HalfCheetah-v4 Walker2d-v4 Ant-v4; do
  for value_loss in mse hlgauss; do
    for seed in 1 2 3 4 5; do
      printf "%s\t%s\t%s\n" "${env_id}" "${value_loss}" "${seed}" >> "${MANIFEST}"
    done
  done
done

# Ablation: HalfCheetah only, matching the paper's CE-vs-categorical-output check.
for value_loss in twohot categorical_mse; do
  for seed in 1 2 3 4 5; do
    printf "%s\t%s\t%s\n" "HalfCheetah-v4" "${value_loss}" "${seed}" >> "${MANIFEST}"
  done
done

echo "Writing outputs to ${OUTPUT_DIR}"
echo "Logs: ${LOG_DIR}"
echo "Jobs: $(wc -l < "${MANIFEST}") | Parallel: ${PARALLEL} | Timesteps/run: ${TIMESTEPS}"

xargs -P "${PARALLEL}" -n 3 -a "${MANIFEST}" bash -c 'run_one "$@"' _

python plot.py \
  --runs-dir "${OUTPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}/plots" \
  --bootstrap "${BOOTSTRAP}" \
  --num-points "${NUM_POINTS}"

echo "Sweep complete. Plots and final table: ${OUTPUT_DIR}/plots"
