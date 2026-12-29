#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${ROOT_DIR}/public/wasm"
mkdir -p "${OUT_DIR}"

if ! command -v emcc >/dev/null 2>&1; then
  echo "ERROR: emcc not found in PATH." >&2
  exit 1
fi

EXPORTS='["_malloc","_free","_sim_init","_sim_set_world","_sim_set_spawn","_sim_set_goal","_sim_set_car_goal","_sim_reset","_sim_step","_sim_step_ai","_sim_get_num_cars","_nn_load_model","_nn_reset_hidden","_nn_reset_hidden_car","_nn_act_batch","_nn_is_loaded","_sim_get_pos","_sim_get_quat","_sim_get_vel","_sim_get_angvel","_sim_get_wheel_spin","_sim_get_wheel_steer","_sim_get_wheel_contact","_sim_get_thruster_level","_sim_get_suction_strength","_sim_get_suction_normal","_sim_get_hull_collision","_sim_get_obs","_sim_get_lidar","_sim_get_peri_lidar","_sim_get_actions","_sim_get_goal"]'

em++ \
  -O3 -msimd128 -std=c++17 -fno-exceptions -fno-rtti -ffp-contract=fast \
  -Wall -Wextra \
  "${SCRIPT_DIR}/sim_engine.cpp" \
  "${SCRIPT_DIR}/nn_infer.cpp" \
  -o "${OUT_DIR}/engine.js" \
  -sMODULARIZE=1 \
  -sEXPORT_ES6=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sENVIRONMENT=web,node \
  -sEXPORTED_FUNCTIONS="${EXPORTS}" \
  -sEXPORTED_RUNTIME_METHODS='["HEAPF32","HEAPU8","HEAP32","ccall","cwrap"]'

echo "Built:"
ls -lh "${OUT_DIR}/engine.js" "${OUT_DIR}/engine.wasm"
echo "Gzipped sizes:"
printf "  engine.js.gz:   %d bytes\n" "$(gzip -9c "${OUT_DIR}/engine.js" | wc -c)"
printf "  engine.wasm.gz: %d bytes\n" "$(gzip -9c "${OUT_DIR}/engine.wasm" | wc -c)"
