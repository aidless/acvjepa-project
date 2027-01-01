#!/usr/bin/env bash
# Run all P0-P8 demos plus the unittest suite; save test log under outputs/.
# Offline: no network, no pip install. Only NumPy and stdlib.
# P7/P8 demos use the built-in synthetic fixture; it is not real trajectory data.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

mkdir -p outputs

PY="${PYTHON:-python3}"

echo "== py_compile =="
"$PY" -m py_compile atb/*.py tests/*.py

echo "== unittest =="
"$PY" -m unittest discover -s tests -v 2>&1 | tee outputs/test_run.log

echo "== P0 demo (random split, synthetic) =="
"$PY" -m atb.p0_audit --demo --n 400 --dim 32 --split random --bootstrap 1000 --out-dir outputs

echo "== P0 demo (group split, synthetic) =="
"$PY" -m atb.p0_audit --demo --n 400 --dim 32 --split group --bootstrap 1000 --out-dir outputs

echo "== P1 demo =="
"$PY" -m atb.p1_action --seeds 3 --n 600 --dim 24 --actions 4 --bootstrap 500 --out-dir outputs

echo "== P2 demo =="
"$PY" -m atb.p2_rollout --n-trajectories 60 --dim 16 --horizon 4 --bootstrap 500 --out-dir outputs

echo "== P2b demo (random split, teacher-forced) =="
"$PY" -m atb.p2b_action_rollout --mode random --seeds 3 --n-trajectories 120 --dim 16 --horizon 4 --bootstrap 500 --out-dir outputs

echo "== P2b demo (held-out action) =="
"$PY" -m atb.p2b_action_rollout --mode held_out_action --seeds 3 --n-trajectories 120 --dim 16 --horizon 4 --bootstrap 500 --out-dir outputs

echo "== P2b demo (unseen tool) =="
"$PY" -m atb.p2b_action_rollout --mode unseen_tool --seeds 3 --n-trajectories 120 --dim 16 --horizon 4 --bootstrap 500 --out-dir outputs

echo "== P5 demo (random split, NumPy JEPA toy) =="
"$PY" -m atb.p5_neural_jepa --mode random --seeds 3 --steps 400 --batch 256 --out-dir outputs

echo "== P5 demo (held-out action) =="
"$PY" -m atb.p5_neural_jepa --mode held_out_action --seeds 3 --steps 400 --batch 256 --out-dir outputs

echo "== P6 demo (random split, SIGReg comparison) =="
"$PY" -m atb.p6_sigreg --mode random --seeds 3 --steps 300 --batch 256 --projections 24 --out-dir outputs

echo "== P6 demo (held-out action) =="
"$PY" -m atb.p6_sigreg --mode held_out_action --seeds 3 --steps 300 --batch 256 --projections 24 --out-dir outputs

echo "== P7 demo (built-in synthetic fixture, group split; not real data) =="
"$PY" -m atb.p7_real_trajectory --fixture --mode group --seeds 3 --out-dir outputs

echo "== P7 demo (built-in synthetic fixture, time split; not real data) =="
"$PY" -m atb.p7_real_trajectory --fixture --mode time --seeds 3 --out-dir outputs

echo "== P7 demo (fixture + optional mini JEPA bridge; not real data) =="
"$PY" -m atb.p7_real_trajectory --fixture --mode group --train-neural-jepa --seeds 2 --out-dir outputs
"$PY" -m atb.p7_real_trajectory --fixture --mode time --train-neural-jepa --seeds 2 --out-dir outputs

echo "== P8 demo (built-in synthetic fixture gate; not real data) =="
"$PY" -m atb.p8_real_vector_gate --fixture --tag fixture --out-dir outputs || echo "P8 gate exit code recorded (PASS/WARN=0, FAIL=1, BLOCKED=2)"

echo "== P3 demo =="
"$PY" -m atb.p3_shadow --n 200 --bootstrap 500 --out-dir outputs

echo "== P4 demo =="
"$PY" -m atb.p4_ab --n-tasks 60 --bootstrap 500 --out-dir outputs

echo "== P3 template smoke =="
"$PY" -m atb.p3_shadow --input templates/p3_shadow_schema.example.jsonl --out-dir outputs

echo "== P4 template smoke =="
"$PY" -m atb.p4_ab --input templates/p4_ab_results.example.csv --out-dir outputs

echo "== P9 demo (dynamics shift, synthetic TTT/OOD) =="
"$PY" -m atb.p9_ttt_shift --seeds 3 --shift 0.6 --out-dir outputs

echo "== P9 demo (in-distribution control; shift == source_var) =="
"$PY" -m atb.p9_ttt_shift --seeds 3 --shift 0.12 --out-dir outputs

echo "== P9b demo (neural MLP TTT vs Ridge-TTT, synthetic) =="
"$PY" -m atb.p9b_neural_ttt --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p9b_neural_ttt --seeds 3 --shift 0.12 --out-dir outputs

echo "== P9c demo (pooled vs leave-one-env-out OOD calibration, synthetic) =="
"$PY" -m atb.p9c_ood_calibration --seeds 3 --shift 0.12 --out-dir outputs
"$PY" -m atb.p9c_ood_calibration --seeds 3 --shift 0.6 --out-dir outputs

echo "== P10 demo (representation-learning TTT from noisy observations, synthetic) =="
"$PY" -m atb.p10_rep_ttt --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10_rep_ttt --seeds 3 --shift 0.12 --out-dir outputs

echo "== P10b demo (decoder-floor gap diagnostics, synthetic) =="
"$PY" -m atb.p10b_gap_diag --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10b_gap_diag --seeds 3 --shift 0.12 --out-dir outputs

echo "== P10c demo (z_dim representation-capacity diagnostic, synthetic) =="
"$PY" -m atb.p10c_capacity --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10c_capacity --seeds 3 --shift 0.12 --out-dir outputs
"$PY" -m atb.p10d_capacity32 --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10d_capacity32 --seeds 3 --shift 0.12 --out-dir outputs
"$PY" -m atb.p10e_readout_loss --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10e_readout_loss --seeds 3 --shift 0.12 --out-dir outputs
"$PY" -m atb.p10f_combined --seeds 5 --shift 0.6 --p10d-json outputs/p10d_capacity32_shift0.6_z16to32_20261229-123610.json --out-dir outputs
"$PY" -m atb.p10f_combined --seeds 5 --shift 0.12 --p10d-json outputs/p10d_capacity32_shift0.12_z16to32_20261229-123616.json --out-dir outputs
"$PY" -m atb.p10g_encoder_ttt --seeds 3 --shift 0.6 --out-dir outputs
"$PY" -m atb.p10g_encoder_ttt --seeds 3 --shift 0.12 --out-dir outputs

echo "== Evidence-ledger audit (documented numbers vs shipped JSON) =="
"$PY" -m atb.audit_numbers

echo "== P9 shift dose-response sweep demo (synthetic) =="
"$PY" -m atb.p9_shift_sweep --seeds 3 --out-dir outputs

echo "== P9 real-stream gate demo (built-in synthetic fixture) =="
"$PY" -m atb.p9_real_stream --fixture --out-dir outputs || echo "P9 real-stream gate exit code recorded (PASS/WARN=0, FAIL=1, BLOCKED=2)"

echo "Done. Artifacts in outputs/."
