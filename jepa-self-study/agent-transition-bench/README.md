# agent-transition-bench (atb)

Offline P0–P10 evaluation toolkit for JEPA-style transition predictors and
Agent state transitions. **Only NumPy + Python standard library.** No torch,
pandas, scipy, sklearn; no network access; all demo data are synthetic.

> **【合成实验】** Every bundled demo and template result is generated
> in-package. It does **not** represent a real Agent rollout, real embeddings,
> or a trained JEPA model. This package audits offline predictors and
> aggregates recorded results; it does not train a world model and does not
> control any Agent.
>
> **中文声明**：本工具包全部 demo 数据均为包内合成器生成，**不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型**。P0–P2 是离线基线/动作条件/轨迹 rollout 评测；P3 仅做影子风险预测的离线校准，**不控制 Agent、不获得动作授权**；P4 仅提供闭环 A/B 结果的聚合模板与虚构样例，**未运行任何真实闭环实验**。

Adapted (rewritten, NumPy-only) from the parent scripts
`jepa_memory_baseline_audit.py` (P0) and `jepa_action_conditioning_experiment.py`
(P1). The original files were not modified and are not imported.

## 1. Install

Requires Python 3.10+ and NumPy 1.26.x.

```bash
cd agent-transition-bench
python3 -m pip install -r requirements.txt   # numpy only; offline if wheel cached
# or rely on the already-installed numpy 1.26.4
```

No other dependency is allowed. Do not add torch/pandas/scipy/sklearn to this
package.

## 2. Layout

```
agent-transition-bench/
  README.md
  requirements.txt
  run_all_demo.sh
  atb/
    __init__.py        # leakage patterns, version
    data.py            # JSONL/NPZ/trajectory load, validation, leak scan, splits
    metrics.py         # cosine, variance_ratio, hit@k, bootstrap, AUC/ECE/Brier, correlation
    baselines.py       # identity/global_mean/kNN/Ridge, action/tool/relation one-hot
    synthetic.py       # P0/P1/P2/P3/P4 synthetic generators
    p0_audit.py        # P0 CLI
    p1_action.py       # P1 CLI
    p2_rollout.py      # P2 CLI
    p3_shadow.py       # P3 CLI (offline calibration + OOD abstention template)
    p4_ab.py           # P4 CLI (A/B aggregation template)
    p5_neural_jepa.py  # P5 NumPy JEPA toy (encoder, EMA target, predictor)
    p6_sigreg.py       # P6 SIGReg characteristic-function regularizer toy
    p7_real_trajectory.py  # P7 offline real-trajectory ingestion + evaluation
    real_vector_gate.py    # P8 core gate checks (data/health/prediction/coverage)
    p8_real_vector_gate.py # P8 gate CLI (gate.json + gate.md)
    p9_ttt_shift.py        # P9 CLI: synthetic dynamics-shift TTT + OOD residual gate
    p9b_neural_ttt.py      # P9b CLI: NumPy MLP TTT vs Ridge-TTT (synthetic)
    p9c_ood_calibration.py # P9c CLI: pooled vs leave-one-env-out OOD calibration
    p10_rep_ttt.py         # P10 CLI: representation-learning TTT from noisy observations
    p10b_gap_diag.py       # P10b CLI: decoder-floor gap diagnostics for P10
    p10c_capacity.py       # P10c CLI: z_dim capacity diagnostic (paired arms)
    p10d_capacity32.py     # P10d CLI: final capacity point z_dim 16->32 + P10c continuity check
    p10e_readout_loss.py   # P10e CLI: latent vs observation-space readout TTT loss
    p10f_combined.py       # P10f CLI: z=32 readout-loss interaction + P10d continuity gate
    p10g_encoder_ttt.py    # P10g CLI: online encoder+predictor TTT (P10g single-factor arm)
    p9_shift_sweep.py      # P9 dose-response sweep across shift values
    p9_real_stream.py      # P9 real-stream JSONL loader + offline TTT/OOD gate
    audit_numbers.py       # evidence-ledger audit: documented numbers vs shipped JSON
    evidence_ledger.json   # 95 ledger entries (file + JSON pointer + expected value)
    reporting.py       # JSON + Markdown report writer with synthetic disclaimer
  tests/               # unittest: leakage, splits, metrics, end-to-end CLI
  templates/           # P3/P4 samples, P7 schema, P8 config, P9 stream example
  outputs/             # real run artifacts (JSON + MD + test log)
```

## 3. Data formats

### 3.1 P0 pairs — JSONL

```json
{
  "group_id": "session-001",
  "timestamp": "2026-12-27T10:00:00+08:00",
  "source": [0.0, 0.0],
  "target": [0.0, 0.0],
  "action": {"name": "submit", "tool": "submit", "relation_type": "draft_to_submitted"},
  "metadata": {"schema_version": "1.0"}
}
```

NPZ alternative: arrays `X` `[N,D]`, `Y` `[N,D]`, optional `groups` `[N]`,
`timestamps` `[N]`.

Validation: source/target must be 1-D, equal dimension, finite; missing
fields raise with row number. Leakage scan rejects source-side keys matching
`state_after`, `tool_result`, `result_`, `next_`, `future_`, `target_`,
`label_` (default strict; `--lenient-leak` downgrades to warning).

### 3.2 P1 pairs

State `X`, next state `Y`, action dict list (`name`, `tool`,
`relation_type`). Encoded as concatenated one-hot blocks; unseen category
values at test time produce an all-zero block (documented one-hot coverage
boundary).

### 3.3 P2 trajectories — JSONL

```json
{
  "trajectory_id": "traj_00001",
  "group_id": "session_0",
  "steps": [
    {"state": [0.1], "action": {"name": "action_0", "tool": "tool_0"},
     "tool_result": "result_step_0", "state_after": [0.2], "failure_class": "none"}
  ],
  "goal_reached": true, "subgoal_done": true, "task_success": true
}
```

Whole trajectories are kept on one side of the split.

### 3.3b P2b action-conditioned trajectories — JSONL

Same trajectory envelope as P2; each step's `action` carries `name`, `tool`,
`relation_type`. The P2b synthetic generator additionally records internal
`action_id` / `tool_id` (integers) only to build train/test masks; they are
not encoded. Transition samples are `X=[state, action_feature]`,
`Y=state_after`.

```json
{
  "trajectory_id": "traj_b_00001",
  "group_id": "session_b_0",
  "steps": [
    {"state": [0.1], "action": {"name": "action_0", "tool": "tool_1",
     "relation_type": "draft_to_submitted"},
     "tool_result": "result_step_0", "state_after": [0.2], "failure_class": "none"}
  ],
  "goal_reached": true, "subgoal_done": true, "task_success": true
}
```

### 3.4 P3 shadow records — JSONL

See `templates/p3_shadow_schema.example.jsonl`. Required fields:
`state_id`, `model_version`, `candidate_action{name,tool}`,
`predicted_failure_class`, `risk_score` `[0,1]`, `uncertainty` `[0,1]`,
`is_ood`, `ground_truth_failure_class`, `recovery_action`, `task_success`.

### 3.5 P4 per-task results — CSV/JSONL

Columns: `arm, task_id, group_id, seed, success, num_actions, rollbacks,
human_takeover, cost_usd, latency_ms, safety_violation, intercepted,
danger_false_reject`. See `templates/p4_ab_results.example.csv`.

### 3.6 P9 real transition stream — JSONL

One row = one observed transition. Required fields:

* `stream`: one of `source_train`, `source_cal`, `target_stream`, `target_eval`
  (aliases: `role` / `split`, plus a few documented role aliases in
  `atb/p9_real_stream.py`).
* `trajectory_id` (alias `session_id`), `step` (non-negative int),
  `environment_id` (alias `env_id`).
* `action`: a string, or `{"name": "...", "tool": "..."}` (canonicalized as
  `name` or `name::tool`). The action vocabulary is fit on `source_train` only.
* `state`, `next_state`: pre-computed finite 1-D vectors of the same dimension.
  No text is embedded by this package.
* `timestamp` optional.

Role semantics: `source_train` fits the frozen Ridge predictor; `source_cal`
calibrates the p95 residual threshold (held-out trajectories); `target_stream`
is the prequential TTT stream; `target_eval` is the held-out target set for
persistent-adaptation evaluation. Trajectories must not overlap across any
train/cal/stream/eval split, and source and target `environment_id` sets must
be disjoint. See `templates/p9_stream_example.jsonl` (schema example only,
synthetic) and the P9 real-stream gate section below.

## 4. Commands

Run everything:

```bash
bash run_all_demo.sh
```

Individual CLIs (all write JSON + Markdown to `--out-dir outputs`):

```bash
# P0 baseline audit
python3 -m atb.p0_audit --demo --n 400 --dim 32 --split group --bootstrap 1000
python3 -m atb.p0_audit --input pairs.jsonl --split time --strict-leak

# P1 action conditioning
python3 -m atb.p1_action --seeds 3 --n 600 --dim 24 --actions 4

# P2 trajectory rollout
python3 -m atb.p2_rollout --n-trajectories 60 --dim 16 --horizon 4

# P2b action-conditioned trajectory rollout (teacher-forced action sequence)
python3 -m atb.p2b_action_rollout --mode random --seeds 3 --n-trajectories 120 --horizon 4
python3 -m atb.p2b_action_rollout --mode held_out_action --seeds 3 --n-trajectories 120
python3 -m atb.p2b_action_rollout --mode unseen_tool --seeds 3 --n-trajectories 120

# P3 shadow offline calibration
python3 -m atb.p3_shadow --n 200
python3 -m atb.p3_shadow --input templates/p3_shadow_schema.example.jsonl

# P4 A/B aggregation
python3 -m atb.p4_ab --n-tasks 60
python3 -m atb.p4_ab --input templates/p4_ab_results.example.csv

# P5 minimal NumPy JEPA toy training (encoder E, EMA target E_t, predictor P)
python3 -m atb.p5_neural_jepa --mode random --seeds 3 --steps 400
python3 -m atb.p5_neural_jepa --mode held_out_action --seeds 3 --steps 400
```

### P5 hyperparameters and metrics

- **Model**: encoder `E(o)=tanh(o W_E + b_E)`; EMA target encoder `E_t`
  (stop-gradient, updated `θ_t ← τ θ_t + (1-τ) θ_online`); predictor
  `P([z_t, a_t])` with one ReLU hidden layer.
- **Ablation 2×2**: action conditioning on/off × EMA on/off; variants
  `state_no_ema`, `state_ema`, `action_no_ema`, `action_ema`.
- **Loss**: MSE between predictor output and the detached target embedding.
  Optional VICReg-style variance/covariance regularization; default weight 0.
- **Metrics**: `train_loss_tail` (final-10% mean training MSE), `mse`,
  `cosine`, `var_ratio`, `eff_rank` (participation ratio), `probe_r2` (ridge
  probe to latent state, test R²), `hit_at_5` (bank = test target embeddings).
- **Data**: high-dim noisy observation `o`, low-dim latent state `s`, discrete
  one-hot action; transition `s_{t+1}=tanh(A s_t + B a_t + ε)`.
- **Limits**: random-projection toy on CPU; no neural backbone, no real
  embeddings, no patches/videos; not I-JEPA / V-JEPA / LeJEPA; no closed loop.

# P6 SIGReg characteristic-function regularization toy
python3 -m atb.p6_sigreg --mode random --seeds 3 --steps 300 --projections 24
python3 -m atb.p6_sigreg --mode held_out_action --seeds 3 --steps 300 --projections 24
```

### P6 SIGReg formula and metrics

- **Projection**: random `D×S` matrix `A` with unit-norm columns;
  `Y = Z @ A` (`N×S`).
- **ECF**: `ecf[s,j] = mean_n exp(i y_ns t_j)`, `t = linspace(-5, 5, 17)`;
  target `φ(t) = exp(-0.5 t²)` (standard Gaussian characteristic function).
- **Loss**: trapezoid-weighted complex L2 error
  `L = (1/S) Σ_s Σ_j w_j |ecf_sj − φ_j|²`.
- **Analytic gradient**: `c = mean cos(ty)`, `s = mean sin(ty)`;
  `dc/dy = −(1/N) t sin(ty)`, `ds/dy = (1/N) t cos(ty)`; `dZ = dY @ A.T`.
  Finite-difference consistency is checked in `tests/test_p6.py`.
- **Variants**: `none` (prediction MSE only), `vicreg` (MSE + variance/cov),
  `sigreg` (SIGReg objective only), `sigreg_pred` (MSE + SIGReg weight).
- **Metrics**: `train_loss_tail`, `mse`, `cosine`, `var_ratio`, `eff_rank`,
  `probe_r2`, `reg_value` (SIGReg loss, or VICReg var+cov total, or 0).
- **Boundary**: small NumPy teaching approximation, not the official PyTorch
  implementation, not ImageNet/real-vision results. The tanh encoder output is
  bounded and cannot match an unbounded `N(0,1)` exactly; an optional
  unbounded linear head (`--head`, default on) produces the SIGReg embedding.

# P7 Real Agent trajectory ingestion layer (offline, NumPy-only)
```bash
python3 -m atb.p7_real_trajectory --fixture --mode group --seeds 3 --out-dir outputs
python3 -m atb.p7_real_trajectory --input path/to/trajectories.jsonl --mode group --out-dir outputs
```

### P7 schema, splits, and metrics

- **Schema**: JSONL step records with aliases for trajectory id, step,
  timestamp, state/observation/embedding vector, next-state vector, action,
  tool, relation type, params, result, error, success, reward. See
  `templates/REAL_TRAJECTORY_SCHEMA.md`; pipeline guide: `REAL_TRAJECTORY_GUIDE.md`.
- **Validation**: rejected rows keep a stable reason (`bad_json`,
  `missing_trajectory_id`, `missing_state_vector`, `text_only_no_vector`,
  `missing_next_vector`, `vector_not_numeric`, `dimension_mismatch`) and are
  listed in the report; parsing never crashes or silently skips. Rows without
  any usable vector raise `MissingVectorError` (`NO_PRECOMPUTED_VECTOR`): no
  external model call, no local embedding inference.
- **Action features**: reuse `encode_action_feature`; vocabulary fit on
  training trajectories only; unseen test action/tool blocks are all-zero and
  counted explicitly (`test_unseen_action_count`, `test_unseen_tool_count`).
- **Splits**: `group` (default, whole trajectories on one side, leakage-safe)
  or `time` (timestamp/step order; trajectories may split across sides, flagged
  in the report).
- **Evaluation**: P2b-style teacher-forced rollout on recorded actions
  (`teacher_forced=true`, `closed_loop=false`); single-step MSE / cosine /
  hit@5, horizon curve (MSE, cosine, multi-hop hit@5, path hit rate), paired
  trajectory-level bootstrap (primary unit `trajectory`; row-level auxiliary).
- **Label-only data**: scalar `success` / `reward` rows produce success rate,
  reward distribution, and per-tool success rate only; `world_model_trained=false`
  and no state world model is claimed.
- **Optional neural bridge**: `--train-neural-jepa` trains a small P5-style
  encoder / EMA target / action-conditioned predictor on the cached P7
  transition vectors (same group/time split; train-only action one-hot with
  unseen all-zero markers). Metrics: `train_loss_tail`, `mse`, `cosine`,
  `var_ratio`, `eff_rank`, `probe_r2`, `hit_at_5` (multi-seed mean±std).
  Below-row / dimension thresholds, label-only data, or a training exception
  produce a structured skip (`neural.enabled=false` + `reason_code` + null
  metrics); no metric is fabricated.
- **Honesty markers**: fixture outputs carry `data_source="built_in_fixture"`,
  `synthetic=true`; real-file outputs carry `data_source="user_provided_file"`,
  `synthetic=false`, `closed_loop=false`. Fixture and template rows are never
  described as real trajectories.

```bash
# Optional mini JEPA on cached vectors (keeps the P7 group/time split)
python3 -m atb.p7_real_trajectory --fixture --mode group --train-neural-jepa --seeds 2 --out-dir outputs
python3 -m atb.p7_real_trajectory --input path/to/trajectories.jsonl --train-neural-jepa --out-dir outputs
```

# P8 Real vector evaluation gate (offline, NumPy-only)
```bash
# Built-in synthetic fixture (clearly marked; not real trajectory results)
python3 -m atb.p8_real_vector_gate --fixture --out-dir outputs

# Consume P7 JSONL records + P7 metrics JSON; optional threshold config
python3 -m atb.p8_real_vector_gate --data path/to/trajectories.jsonl \
  --metrics outputs/p7_real_trajectory_group_*.json \
  --config templates/gate_config.example.json --out-dir outputs
```

### P8 gate families and statuses

- **Checks** each report `id / name / status / severity / measured / threshold /
  evidence / remediation`. Statuses: `PASS`, `FAIL`, `WARN`, `BLOCK`, `SKIP`,
  `INCONCLUSIVE`; severities: `BLOCK`, `WARN`.
- **Data and split blockers (BLOCK)**: required fields, finite vectors,
  dimension consistency, duplicate `(trajectory_id, step)`, next-state presence,
  train/test trajectory overlap, optional time order, minimum rows / trajectories.
- **Vector health (BLOCK or WARN per config)**: state spread, effective rank
  (participation ratio), mean off-diagonal cosine, near-duplicate ratio.
- **Prediction validity**: required strong baselines present; finite main
  metrics; action-conditioned gain judged by a trajectory-level paired
  bootstrap (whole-trajectory resampling; row-level is auxiliary only).
  Insufficient evidence (too few trajectories, CI crossing 0) returns
  `INCONCLUSIVE`, never a direct `PASS`. Optional P5 neural and P6 SIGReg
  results are `SKIP` when absent; SIGReg is a collapse reference only and does
  not replace the prediction-gain gate.
- **Action / tool coverage**: unseen action/tool ratios and all-zero one-hot
  ratio; unseen categories are marked explicitly, never treated as normal.
- **Summary**: `overall_status ∈ {PASS, FAIL, WARN, BLOCKED}`; exit codes
  PASS=0, WARN=0 (flagged), FAIL=1, BLOCKED=2. The CLI exit code matches the
  report and is covered by `tests/test_p8.py`.

> **Threshold honesty**: every default threshold in `real_vector_gate.py`,
> `templates/gate_config.example.json`, and the generated `gate.md` is a
> **teaching / CI placeholder**; it must be calibrated against real data and the
> task and is **not a universal scientific standard**.

Tests:

```bash
python3 -m py_compile atb/*.py tests/*.py
python3 -m unittest discover -s tests -v
```

### P9 dynamics-shift TTT and OOD (synthetic, NumPy-only)

```bash
# Shifted target (default shift=0.6)
python3 -m atb.p9_ttt_shift --seeds 5 --shift 0.6 --out-dir outputs

# In-distribution control (shift == source_var = 0.12)
python3 -m atb.p9_ttt_shift --seeds 5 --shift 0.12 --out-dir outputs
```

- **Data**: shared state matrix `A` and base action-effect table `B0` generate
  `s_{t+1} = tanh(A s_t + B[a_t] + eps)`. Each source environment draws
  `B_g = B0 + N(0, source_var)`; the target environment draws
  `B_target = B0 + N(0, shift)`. `shift == source_var` is the in-distribution
  control; larger `shift` is a deployment-time dynamics shift.
- **Predictor**: Ridge on `[s_t, onehot(a_t), 1]` fit on source transitions
  only (the frozen source model). TTT = prequential online update of the
  sufficient statistics with each observed target transition: predict the
  next state first, then observe the true next state and update. No reward or
  extra label is used. Oracle Ridge fitted on all target rows is an in-sample
  upper bound only and is not deployable.
- **Metrics**: one-step MSE/cosine on the post-warmup target stream tail (TTT)
  vs the frozen predictor on the same rows; paired trajectory-group bootstrap
  of the TTT−frozen squared-error difference; block-wise prequential MSE
  adaptation curve; teacher-forced rollout error at h=1..H on fresh target
  trajectories for frozen / adapted-at-end / oracle; OOD gate AUROC of frozen
  residuals (source-eval vs shifted target) with the p95 source residual
  threshold and target flag rate.
- **Shipped run**: `outputs/p9_ttt_shift_shift0.6_*.{json,md}` (shifted) and
  `outputs/p9_ttt_shift_shift0.12_*.{json,md}` (control), 5 seeds each.
  Synthetic only; does not train a real JEPA world model, does not plan or
  control any Agent.

### P9b neural predictor TTT vs Ridge-TTT (synthetic, NumPy-only)

```bash
python3 -m atb.p9b_neural_ttt --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p9b_neural_ttt --seeds 5 --shift 0.12 --out-dir outputs
```

- **Same stream as P9**: the generator and RNG call order are identical; a test
  asserts Ridge frozen / TTT / oracle numbers match P9 for the same config.
- **Predictor**: a small NumPy MLP (`[state, action onehot]` -> 32 tanh hidden
  units -> next state) trained on source transitions only. MLP-TTT copies the
  source weights and performs one prequential Adam step per observed target
  transition (predict first, then observe and update). Offline oracles fitted
  on all target rows are in-sample upper bounds only.
- **Report**: full/tail MSE and cosine for `ridge_frozen`, `ridge_ttt`,
  `ridge_oracle`, `mlp_frozen`, `mlp_ttt`, `mlp_oracle`; paired trajectory-group
  bootstrap of MLP-TTT minus Ridge-TTT; block adaptation curves; residual OOD
  AUROC for both frozen models.
- **Shipped run (5 seeds)**: `outputs/p9b_neural_ttt_shift0.6_20261229-115041.*`
  (shift 0.6), `...shift0.12_20261229-115043.*` (control). Shift 0.6 tail MSE:
  Ridge-TTT 0.0781 vs MLP-TTT 0.0156; paired diff −0.0626 ± 0.0099, 5/5 seeds
  CI95 upper < 0. Control tail MSE: Ridge-TTT 0.0140 vs MLP-TTT 0.0092; diff
  −0.0048 ± 0.0012, 5/5. OOD AUROC at shift 0.6: Ridge 0.9893, MLP 0.9997;
  at control: Ridge 0.5476, MLP 0.7200. Synthetic toy only; the MLP is not a
  JEPA encoder.

### P9c model-aware OOD calibration: pooled vs leave-one-env-out (synthetic)

```bash
python3 -m atb.p9c_ood_calibration --seeds 5 --shift 0.12 --out-dir outputs
python3 -m atb.p9c_ood_calibration --seeds 5 --shift 0.6 --out-dir outputs
```

P9b's control exposed a calibration caveat: the MLP residual gate had AUROC
0.72 and a 24.2% target flag rate at the pooled source-eval p95 threshold.
This diagnostic compares two reference distributions for each frozen model:
`pooled_source_eval` (full model evaluated on held-out rows from seen source
environments) and `leave_one_env_out` (a separate model fit on the other source
environments, scored on the held-out environment). AUROC is rank-based and
invariant under monotone calibration; the change is in threshold and flag rate.

- **Control (shift=0.12, 5 seeds)**: MLP threshold rises from 0.0183 to 0.0286
  (LOEO/pooled = 1.5626); target flag rate drops from 0.2418 to 0.0423, close
  to the nominal 5% source reference (LOEO source flag 0.05; pooled source-eval
  at the LOEO threshold 0.0055). Ridge: threshold 0.0587→0.0662, target flag
  0.0035→0.0025. AUROC unchanged (Ridge 0.5476, MLP 0.7200).
- **Shift (shift=0.6)**: detection is retained: Ridge target flag 0.9793→0.9635,
  MLP 0.9988→0.9965; AUROC unchanged (0.9893 / 0.9997).
- **Residual means** explain the gap: control MLP pooled source eval 0.0086 vs
  LOEO source 0.0132 vs target 0.0137; Ridge 0.0256 / 0.0307 / 0.0236.
- **Shipped run**: `outputs/p9c_ood_calibration_shift0.12_20261229-120609.*`,
  `outputs/p9c_ood_calibration_shift0.6_20261229-120611.*`. Synthetic toy only;
  LOEO calibration is not a universal fix and thresholds remain placeholders.

### P10 representation-learning TTT from noisy observations (synthetic)

```bash
python3 -m atb.p10_rep_ttt --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p10_rep_ttt --seeds 5 --shift 0.12 --out-dir outputs
```

- **Observation setting**: fixed random projection `o_t = s_t W_obs + noise`
  (`o_dim=32`, `obs_noise=0.10`) hides the latent state from the model; the P9
  stream/seed is unchanged (observations use a separate RNG).
- **Representation model**: P5-style NumPy encoder E, EMA target encoder E_t and
  action-conditioned predictor P; source training minimizes latent prediction
  MSE against `E_t(o_{t+1})`. On target, the encoder/target stay frozen; two
  prequential arms adapt the predictor readout only (`rep_readout_ttt`) or the
  whole predictor (`rep_predictor_ttt`) against `E_t(o_{t+1})`.
- **Fair baseline**: a direct observation MLP maps `[o_t, action onehot]` to
  `o_{t+1}` and performs the same prequential TTT; P10 predictions are decoded
  to observations with a source-only ridge decoder for the common metric.
- **Shipped run (5 seeds)**: `outputs/p10_rep_ttt_shift0.6_20261229-121625.*`
  (shift 0.6), `...shift0.12_20261229-121627.*` (control).
  - shift 0.6, latent tail MSE: frozen 0.0791 → readout 0.0292 → predictor
    0.0255; observation tail MSE: rep frozen 0.2332 → readout 0.1527 →
    predictor 0.1475; direct obs frozen 0.1910 → direct obs TTT 0.0449.
  - Paired tail differences (shift 0.6): readout−frozen latent −0.0499±0.0160
    (5/5 CI<0); readout−direct obs TTT **+0.1078±0.0236 (0/5 CI<0)**;
    predictor−direct obs TTT +0.1026±0.0247 (0/5). The direct observation MLP
    wins in observation space in this toy.
  - Control shift 0.12: direct obs TTT is slightly worse than frozen
    (+0.0075±0.0045, 0/5 CI<0); representation arms are flat. TTT at control is
    not guaranteed to help with noisy single-row updates.
- Synthetic toy only: the encoder is not a real JEPA encoder and the decoder is
  a linear diagnostic; a positive rep-minus-direct gap is reported as a negative
  result, not hidden.

### P10b decoder-floor gap diagnostics (synthetic)

```bash
python3 -m atb.p10b_gap_diag --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p10b_gap_diag --seeds 5 --shift 0.12 --out-dir outputs
```

Diagnoses whether P10's observation-space gap is caused by the decoder or by
the latent predictor. It compares the P10 ridge decoder with a small MLP decoder
fit on source embeddings and reports the **decoder floor**: MSE of decoding the
true target embedding `E_t(o_{t+1})` to the observed `o_{t+1}`. No latent
predictor using the same decoder can beat this floor.

- **Shift 0.6 (5 seeds)**: target_true floor linear 0.1366±0.0257, MLP
  0.1370±0.0244; direct observation MLP-TTT 0.0449±0.0037; P10 readout obs
  0.1527±0.0246 (linear) / 0.1539±0.0220 (MLP). The readout TTT is already near
  the floor; a MLP decoder does not lower it (paired readout MLP−linear
  +0.00115±0.00644, 1/5 CI<0).
- **Control 0.12**: target_true floor linear 0.0915±0.0183, MLP 0.0906±0.0153;
  direct observation MLP-TTT 0.0357±0.0029; P10 readout obs 0.0965±0.0207 /
  0.0954±0.0184. The floor is still above the direct baseline.
- **Conclusion in this toy**: the observation-space gap is dominated by the
  lossy latent representation/encoder (even true target embeddings decode
  above the direct model), not by nonlinearity of the decoder. Next diagnostic
  target is representation capacity/training (P10c).
- **Shipped run**: `outputs/p10b_gap_diag_shift0.6_20261229-122347.*`,
  `outputs/p10b_gap_diag_shift0.12_20261229-122351.*`. Synthetic toy only; the
  floor uses true target embeddings as a diagnostic, not a deployable model.

### P10c representation-capacity diagnostic: only z_dim changes (synthetic)

```bash
python3 -m atb.p10c_capacity --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p10c_capacity --seeds 5 --shift 0.12 --out-dir outputs
```

Same stream, seeds, decoders and direct observation MLP as P10b; the only
between-arm change is `z_dim` 8→16 (arm names `cap_small` / `cap_large`). The
runner calls P10b twice and reports floors, observation MSE, and per-seed
paired changes. Latent MSE values are not comparable across z_dim because the
target embedding space changes; observation-space metrics are.

- **Shift 0.6 (5 seeds)**: target_true floor linear 0.1366±0.0257 → 0.0561±0.0118
  (paired −0.0804±0.0160, 5/5 lower); MLP-decoder floor 0.1370→0.0580; P10
  readout observation MSE 0.1527→0.0955; predictor 0.1475→0.0901; direct
  observation MLP-TTT unchanged 0.0449. Readout−direct gap narrows from
  +0.1078±0.0236 (0/5 CI<0) to +0.0506±0.0128 (0/5).
- **Control 0.12**: floor 0.0915→0.0414; readout obs 0.0965→0.0575; direct 0.0357;
  readout−direct +0.0608→+0.0218 (0/5 CI<0).
- **Conclusion in this toy**: capacity is a real bottleneck; z_dim=16 roughly
  halves the observation gap but does not beat the direct observation MLP.
  The floor is still slightly above the direct baseline. Synthetic only.
- **Shipped run**: `outputs/p10c_capacity_shift0.6_z8to16_20261229-122944.*`,
  `outputs/p10c_capacity_shift0.12_z8to16_20261229-122949.*`.

### P10d final capacity point: z_dim 16 → 32 with P10c continuity check (synthetic)

```bash
python3 -m atb.p10d_capacity32 --seeds 5 --shift 0.6 \
  --p10c-json outputs/p10c_capacity_shift0.6_z8to16_20261229-122944.json --out-dir outputs
python3 -m atb.p10d_capacity32 --seeds 5 --shift 0.12 \
  --p10c-json outputs/p10c_capacity_shift0.12_z8to16_20261229-122949.json --out-dir outputs
```

Same runner and stream as P10c; the only between-arm change is `z_dim`
16→32. With `--p10c-json`, the small arm (z=16) must reproduce P10c's large
arm; any aggregate metric differing by more than 1e-9 raises, so the chain
P10c→P10d is verified rather than assumed (shipped runs: max abs diff 0.0,
`config.continuity_with_p10c.verified=true`).

- **Shift 0.6 (5 seeds)**: target_true floor linear 0.0561±0.0118 → 0.0095±0.0034
  (paired −0.0467±0.0098, 5/5 lower); MLP floor 0.0580→0.0117; P10 readout
  observation MSE 0.0955→0.0717 (paired −0.0238±0.0194, 4/5 lower); predictor
  0.0901→0.0720; direct observation MLP-TTT unchanged 0.0449. Readout−direct
  gap narrows from +0.0506±0.0128 to +0.0268±0.0078 (still 0/5 CI<0).
- **Control 0.12**: floor 0.0414→0.0062; readout 0.0575→0.0356; direct 0.0357;
  readout−direct −0.0002±0.0031 (2/5 CI<0) — a statistical tie.
- **Conclusion in this toy (P10 line closed)**: the floor is now far below the
  direct baseline (0.0095 vs 0.0449), so decoder capacity/nonlinearity is no
  longer the bottleneck; yet on the shifted stream the P10 readout observation
  MSE still loses (0/5 seeds). The residual gap sits in the online
  readout/predictor adaptation on top of this representation, not in the
  representation's decoder floor. Representative negative result for the P10
  observation-setting line; synthetic only.
- **Shipped run**: `outputs/p10d_capacity32_shift0.6_z16to32_20261229-123610.*`,
  `outputs/p10d_capacity32_shift0.12_z16to32_20261229-123616.*`.

### Evidence-ledger audit (documented numbers vs shipped JSON)

```bash
python3 -m atb.audit_numbers
python3 -m atb.audit_numbers --json-out outputs/audit_numbers.json
```

`atb/evidence_ledger.json` binds the 95 headline numbers quoted in
`项目状态.md` / `交接摘要-20261229.md` to the shipped report JSON they came
from: each entry is file + JSON pointer + expected rounded value + tolerance.
The audit resolves each pointer and fails (exit 1) on a missing file, missing
pointer, out-of-tolerance value, a report that does not declare
`synthetic=true`, or one that claims a closed loop. Shipped state:
**95/95 PASS**. It does not re-run experiments and does not replace their
tests; it only keeps the quoted digits and the synthetic/real boundary honest.

### P10e readout-TTT loss space: latent vs observation MSE (synthetic)

```bash
python3 -m atb.p10e_readout_loss --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p10e_readout_loss --seeds 5 --shift 0.12 --out-dir outputs
```

Changes only the readout-TTT gradient: `latent` arm updates the readout on
latent MSE to `E_t(o_{t+1})` (the P10 baseline); `obs` arm updates it on
observation MSE through the same source-only ridge decoder `D`. Stream,
seeds, encoder/target encoder, decoder, learning rate, prequential order and
the direct observation MLP-TTT baseline are identical; the predictor-TTT,
frozen and direct arms are bit-identical across the two arms (only the
readout may differ).

- **Shift 0.6 (5 seeds)**: obs readout tail MSE 0.1527±0.0246 (latent) →
  0.1010±0.0186 (obs); paired obs−latent −0.0518±0.0217, 5/5 lower. Latent
  readout MSE trades off: 0.0292→0.0536. Readout−direct gap narrows from
  +0.1078±0.0236 to +0.0561±0.0170, still 0/5 CI<0 (direct 0.0449).
- **Control 0.12**: obs readout 0.0965→0.0735; gap +0.0608→+0.0377 (0/5).
- **Conclusion in this toy**: readout loss-space mismatch is part of the
  residual gap (roughly halves it), but observation-aligned readout TTT still
  loses to the direct observation MLP-TTT. With P10b–P10d (decoder
  nonlinearity/capacity ruled out) this leaves the frozen source encoder /
  online adaptation procedure as the unresolved part; no claim that the line
  is fixed. Synthetic only.
- **Shipped run**: `outputs/p10e_readout_loss_shift0.6_latentvsobs_20261229-125733.*`,
  `outputs/p10e_readout_loss_shift0.12_latentvsobs_20261229-125738.*`.

### P10f readout-loss x capacity interaction at z=32 (synthetic)

```bash
python3 -m atb.p10f_combined --seeds 5 --shift 0.6 \
  --p10d-json outputs/p10d_capacity32_shift0.6_z16to32_20261229-123610.json --out-dir outputs
python3 -m atb.p10f_combined --seeds 5 --shift 0.12 \
  --p10d-json outputs/p10d_capacity32_shift0.12_z16to32_20261229-123616.json --out-dir outputs
```

Fixed `z_dim=32`; only the readout-TTT loss changes (`latent` MSE vs `obs`
MSE through the source-fit decoder). The latent arm must reproduce P10d's
z=32 arm (readout/direct/gap mean+std) and the `--p10d-json` gate fails
closed otherwise (shipped runs: max abs diff 0.0). Pre-registered question:
does the P10e obs-aligned readout fix transfer to z=32?

- **Shift 0.6 (5 seeds)**: latent readout 0.0717±0.0090 (P10d arm),
  obs readout 0.1068±0.0260; paired obs−latent +0.0351±0.0212, 0/5 lower.
  readout−direct gap 0.0268→0.0619 (0/5 CI<0). It gets worse, not better.
- **Control 0.12**: latent readout 0.0356 (tie with direct), obs readout
  0.0628; paired +0.0272±0.0110, 0/5 lower; gap −0.0002→+0.0271.
- **Conclusion in this toy**: the P10e loss-space fix does not combine with
  z=32 capacity; the two effects interact and the best-known configuration
  remains z=32 with latent-loss readout (0.0717, gap +0.0268), which still
  loses to the direct observation MLP-TTT 0.0449. The P10 line stays a
  negative result in observation space. Synthetic only.
- **Shipped run**: `outputs/p10f_combined_shift0.6_z32_interaction_20261229-130740.*`,
  `outputs/p10f_combined_shift0.12_z32_interaction_20261229-130746.*`.

### P10g online encoder adaptation: encoder+predictor TTT (synthetic)

```bash
python3 -m atb.p10g_encoder_ttt --seeds 5 --shift 0.6 --out-dir outputs
python3 -m atb.p10g_encoder_ttt --seeds 5 --shift 0.12 --out-dir outputs
```

Single-factor extension of P10's predictor-TTT arm: the online encoder `E`
is also updated prequentially on the target stream (predict first, then the
latent-MSE gradient through the predictor into `E`), while the target encoder
stays frozen. Stream, seeds, source training, decoder, learning rate and the
direct observation MLP-TTT baseline are the P10 defaults. `run_p10` gains an
opt-in `encoder_ttt` flag; default reports are unchanged (no extra arm).

- **Shift 0.6 (5 seeds)**: encoder+predictor arm obs MSE 0.1616±0.0267, i.e.
  **worse** than predictor-TTT 0.1475 (paired +0.0141±0.0043, 0/5 CI<0) and
  readout-TTT 0.1527 (+0.0088); still better than frozen 0.2332 (−0.0716,
  5/5 lower). readout−direct for the new arm: +0.1166±0.0258 (0/5 CI<0).
- **Control 0.12**: encoder+predictor 0.1114 worse than predictor 0.0984
  (+0.0129, 0/5) and even worse than frozen 0.0938 (+0.0176, 0/5); direct
  0.0357.
- **Conclusion in this toy**: adapting the online encoder this way does not
  close the gap — it degrades the predictor-TTT arm. With P10b–P10f (decoder
  nonlinearity/capacity, readout loss space, z=32 interaction) this leaves the
  frozen target encoder / this online adaptation method as the unresolved
  part; the direct observation MLP-TTT remains best (0.0449). P10 line stays
  a negative result in observation space. Synthetic only.
- **Shipped run**: `outputs/p10g_encoder_ttt_shift0.6_enc_ttt_20261229-132544.*`,
  `outputs/p10g_encoder_ttt_shift0.12_enc_ttt_20261229-132547.*`.

### P9 shift dose-response sweep (synthetic)

```bash
python3 -m atb.p9_shift_sweep --seeds 5 --out-dir outputs
# custom doses: --shifts 0.12,0.3,0.6
```

Runs the P9 protocol at shifts `0, 0.06, 0.12, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8,
1.0` with the same seeds; `shift == source_var` (0.12) is the in-distribution
control. Writes a dose-response table (frozen/TTT/oracle MSE, drop %, paired
bootstrap, OOD AUROC and flag rate), per-seed rows, and Pearson/Spearman
trends. Shipped run: `outputs/p9_shift_sweep_n10_20261229-115233.*`. In this
synthetic run Spearman(shift, drop%) = 1.0 and Spearman(shift, OOD AUROC) =
1.0; AUROC is 0.31 at shift 0, 0.55 at the 0.12 control, 0.989 at 0.6 and
0.998 at 1.0. Synthetic dose-response only; not a universal law.

### P9 real-stream gate (offline JSONL, NumPy-only)

```bash
python3 -m atb.p9_real_stream --fixture --out-dir outputs
python3 -m atb.p9_real_stream --data my_p9_stream.jsonl --out-dir outputs
python3 -m atb.p9_real_stream --data ... --config thresholds.json --out-dir outputs
python3 -m atb.p9_real_stream --fixture --calibration loeo --out-dir outputs
```

Consumes the four-role JSONL described in §3.6 and writes
`p9_real_stream_gate_<tag>_<ts>.{json,md}`. Data/split blockers include missing
roles, invalid rows (explicitly dropped with reasons), dimension mismatch,
duplicate `(trajectory_id, step)` keys, trajectory/environment overlap, and
minimum sample sizes. Evaluation fits frozen Ridge on `source_train`, sets the
p95 residual threshold on `source_cal`, runs prequential TTT on
`target_stream`, reports OOD AUROC/flag rate, and compares frozen vs adapted
MSE on held-out `target_eval` with trajectory-group bootstrap. Statuses and exit
codes follow P8: PASS/WARN=0, FAIL=1, BLOCKED=2; INCONCLUSIVE rolls into WARN.
Built-in fixture output: `outputs/p9_real_stream_gate_fixture_20261229-115703.*`
(PASS; synthetic fixture only, not real evidence). All thresholds are
teaching/CI placeholders.

**Calibration option** (`calibration`: `pooled` default, or `loeo`; CLI
`--calibration loeo`). `loeo` replaces the threshold reference with
leave-one-environment-out residuals: for each environment in `source_cal`,
fit Ridge on all `source_train` + `source_cal` rows from the *other*
environments and score that environment's rows; the gate threshold is the
p95 of these residuals. It needs source_cal to cover ≥2 source environments
and a non-empty training pool after each exclusion, else
`data.calibration` is BLOCK. AUROC still uses pooled full-source `source_cal`
residuals vs target residuals, so threshold choice does not change it.
Fixture (synthetic, shift 0.6): pooled threshold 0.0417 → LOEO 0.0501,
AUROC 0.9969 unchanged, target flag rate 1.0 both; LOEO residual mean 0.0322
over 40 rows. Shipped run:
`outputs/p9_real_stream_gate_fixture_loeo_20261229-124137.*` (PASS; synthetic
fixture only). Real data are still needed before calibrating thresholds.

## 5. Output fields

Each JSON records `config` (n, dim, split, seed, knn_k, ridge_alpha,
bootstrap), per-method/per-arm metrics, and `report_meta` (synthetic flag,
disclaimer, timestamp, seed). Markdown mirrors the JSON with method/arm
tables and CI-crosses-zero notes.

- **cos_mean**: mean pairwise cosine between prediction and target.
- **variance_ratio**: Var(pred)/Var(target); NaN when target variance ≈ 0.
- **hit@5**: fraction whose true target appears in top-5 cosine candidates;
  NaN for empty query set or empty bank.
- **bootstrap_minus_global_mean**: paired bootstrap CI for the method minus
  global-mean baseline; group-level resampling when groups are available.
- **AUC-ROC**: rank-based Mann–Whitney, ties 0.5; NaN with one class only.
- **ECE**: equal-width bin calibration error; **Brier**: mean squared
  probability error.
- **Pearson / Spearman**: progress score vs task success; correlation ≠
  causation.

## 6. P0–P10 gate conditions (chapter 17)

| Stage | Gate |
|---|---|
| P0 | Four methods (identity, global_mean, source-kNN, Ridge) report cosine, variance_ratio, hit@5 in raw and standardized space; formal generalization uses group or time split; method beats global_mean only when paired 95% CI excludes 0; no future-field leakage in source features. |
| P1 | Multi-seed mean/std complete for random, held-out action, held-out tool splits; gain over state baseline confirmed by paired CI; held-out degradation of one-hot action conditioning reported honestly; persistent state and action components documented. |
| P2 | Rollout error reported per horizon h=1..H; multi-hop mh@5 and path hit rate separate from single-hop hit@5; trajectory split never crosses; progress–success correlation reported with non-causation note. |
| P2b | Action features reuse `encode_action_feature` (name/tool/relation one-hot), vocabulary fit on train only; single-step MSE/cosine/hit@5 reported in raw and standardized space; teacher-forced rollout h=1..H with mh@5 and path hit rate; multi-seed mean/std; paired trajectory-level bootstrap CI (unit=`trajectory`, primary; row-level auxiliary); held-out action and unseen-tool splits report the all-zero unseen-category boundary without masking; `teacher_forced=true`, `closed_loop=false`. |
| P3 | Risk discrimination (AUC), calibration (ECE, Brier) quantified; OOD records produce high uncertainty and abstain; predictions traceable via state_id/model_version; shadow mode grants no action authorization. |
| P4 | Per-task success, actions, rollbacks, takeover, cost, latency, violation, intercept, false-reject aggregated with mean/std/bootstrap CI; arm-vs-baseline difference CI; group/time holdout and multiple seeds; conclusions limited to evaluation environment. |
| P5 | Encoder E, EMA target E_t (stop-gradient, EMA updated from online only), action predictor P trained on synthetic random-projection pairs; 2×2 ablation (action on/off × EMA on/off) reported with multi-seed mean/std; metrics train_loss_tail, MSE, cosine, variance_ratio, effective_rank, linear_probe_r2, hit@5; held-out action encoded all-zero with coverage-boundary note; `closed_loop=false`; self-supervised latent prediction, teacher forcing not applicable. |
| P6 | SIGReg via random unit projections and empirical characteristic function against the Gaussian target; analytic gradient `dZ = dY @ A.T` verified against finite differences; variants none / VICReg / SIGReg / SIGReg+prediction compared across ≥3 seeds with mean/std; metrics MSE, cosine, var_ratio, eff_rank, probe_r2, reg_value, tail loss; bounded-activation and toy-approximation limits documented; `closed_loop=false`, `experiment_kind=synthetic_toy_sigreg`. |
| P7 | JSONL schema recognition across field aliases; bad/missing/mismatched rows collected with reasons instead of silent skips; missing pre-computed vector raises `NO_PRECOMPUTED_VECTOR`; action one-hot vocabulary train-only with explicit unseen all-zero counts; group split keeps trajectories intact (time split flagged as possibly splitting trajectories); teacher-forced single-step MSE/cosine/hit@5, horizon curve, trajectory-level bootstrap; label-only data reports success/reward statistics with `label_only_world_model_trained=false`; fixture marked `built_in_fixture`/`synthetic=true`, `closed_loop=false`. |
| P8 | Four check families: data/split blockers, vector health, prediction validity (strong baselines + trajectory-level paired bootstrap; insufficient evidence → INCONCLUSIVE), action/tool coverage; each check carries id/name/status/severity/measured/threshold/evidence/remediation; optional P5/P6 inputs SKIP when absent; summary `overall_status` with exit codes PASS=0, WARN=0, FAIL=1, BLOCKED=2; thresholds are teaching/CI placeholders to be calibrated on real data. |
| P9 | Synthetic dynamics-shift protocol: source envs `B_g = B0 + N(0, source_var)`, target `B = B0 + N(0, shift)` (`shift == source_var` control); frozen source Ridge vs prequential online TTT (predict, observe, update) vs in-sample oracle; tail MSE/cosine, paired trajectory-group bootstrap MSE difference, block adaptation curve, teacher-forced rollout h=1..H on fresh target trajectories, OOD residual AUROC + p95-source flag rate; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_ttt_ood`. |
| P9b | Same P9 stream (same seed and RNG call order; Ridge numbers match P9 for the same config); source-trained NumPy MLP vs frozen, prequential per-row Adam TTT, in-sample offline oracles; full/tail MSE and cosine; paired trajectory-group bootstrap of MLP-TTT minus Ridge-TTT; block adaptation curves; residual OOD AUROC for both frozen predictors; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_neural_ttt_ood`. |
| P9c | Model-aware OOD calibration on the P9/P9b stream: pooled source-eval p95 threshold vs leave-one-environment-out thresholds (separate source model per held-out environment); threshold ratio and source/target flag rates for Ridge and MLP; AUROC reported and invariant under monotone calibration; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_ood_calibration`. |
| P10 | Observation setting from P9 latent stream via fixed random projection plus noise; P5-style encoder/EMA target encoder/action-conditioned predictor trained on source latent prediction; target arms adapt predictor readout or whole predictor against `E_t(o_{t+1})`; fair direct observation MLP-TTT baseline; source-only ridge decoder to observation space; paired trajectory-group bootstrap of latent and observation tail MSE; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_representation_ttt`. |
| P10b | P10 gap diagnostics: linear ridge vs small MLP decoder fit on source embeddings; decoder floor = MSE of decoding the true target embedding `E_t(o_{t+1})` to `o_{t+1}`; P10 frozen/readout/predictor arms re-scored under each decoder against the direct observation MLP-TTT; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_representation_gap_diagnostics`. |
| P10c | Capacity diagnostic: same P10/P10b stream, seeds, decoders and direct baseline; only `z_dim` 8→16 changes between paired arms; reports linear/MLP decoder floors, observation MSE, and paired seed-level large-minus-small differences; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_representation_capacity_diagnostic`. |
| P10d | Final capacity point: same P10b/P10c runner; only `z_dim` 16→32 changes; optional `--p10c-json` gate requires the z=16 arm to reproduce P10c's large arm (max abs diff ≤1e-9) or raises; reports floors, observation MSE, paired large-minus-small differences; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_representation_capacity_final_point`. |
| P9-real | Four-role JSONL (`source_train` / `source_cal` / `target_stream` / `target_eval`) with pre-computed state/next-state vectors, action, trajectory/session and environment ids; explicit dropped rows with reasons; dimension, duplicate, step-order, leakage, sample-size and unseen-action checks; p95 `source_cal` residual threshold (pooled default) or leave-one-environment-out p95 reference (`calibration=loeo`, requires ≥2 source_cal environments else BLOCK), prequential Ridge TTT on `target_stream`, OOD AUROC (always pooled source vs target), frozen-vs-adapted evaluation on held-out `target_eval` with trajectory-group bootstrap; P8-style statuses/exit codes; `closed_loop=false`, `experiment_kind=p9_real_stream_gate`. |
| P10f | z=32 readout-loss interaction: fixed z_dim=32, only readout-TTT loss changes (`latent` vs `obs`); latent arm must reproduce P10d's z=32 arm (readout/direct/gap mean+std) or `--p10d-json` fails closed; reports paired obs−latent and readout-minus-direct; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_readout_loss_capacity_interaction`. |
| P10g | Online encoder adaptation: opt-in `encoder_ttt` adds prequential updates of online E to predictor TTT (target encoder frozen); single-factor extension of P10; reports encoder arm obs/latent MSE, per-seed bootstrap vs direct/predictor and seed-level vs readout/frozen; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_encoder_ttt_diagnostic`. |
| P10e | Readout-loss diagnostic: only the readout-TTT gradient changes (`latent` MSE to E_t(o_{t+1}) vs `obs` MSE through the source-only ridge decoder); predictor-TTT/frozen/direct arms bit-identical across arms; reports readout observation/latent MSE, paired obs−latent differences and readout-minus-direct bootstrap; `closed_loop=false`, `experiment_kind=synthetic_dynamics_shift_readout_loss_diagnostic`. |
| audit-numbers | Evidence-ledger gate: 75 documented headline numbers resolved by JSON pointer against shipped output JSON; exits 0 only if every value is within tolerance, every referenced report declares `synthetic=true`, and none claims a closed loop; missing files/pointers fail closed. |

## 7. Limits and blockers

### Limits (by design)

- Synthetic generators only; no real embeddings, no real Agent logs, no trained
  JEPA world model.
- NumPy-only baselines and small NumPy MLP toys (P5, P9b); no pretrained
  transformer/video encoder and no large-scale JEPA world model.
- P3 scores recorded predictions offline; it does not run the Agent.
- P4 aggregates recorded rows; it does not execute a closed-loop experiment.
- P5 is a NumPy MLP toy on random projections: no convolutional/transformer
  backbone, no patch or video tokens, no EMA momentum encoder at scale, no
  real embeddings; it does not train a real I-JEPA / V-JEPA / LeJEPA or an
  Agent world model. It predicts a detached target embedding offline and does
  not issue actions or run episodes.
- P6 SIGReg is a small NumPy teaching approximation of the characteristic-
  function regularizer; it does not use the official PyTorch code, real
  images, patches, or a large encoder. VICReg terms are kept only as a
  separate comparison and are not labeled SIGReg.
- P7 parses and evaluates offline cached vectors only; it does not embed text,
  call external models, run local inference, or train a neural world model in
  the fixture run. Label-only datasets produce outcome/risk statistics, not a
  transition model. Fixture and template rows are synthetic and must not be
  reported as real Agent trajectories.
- P8 evaluates cached P7/P5/P6 artifacts and pre-computed vectors offline; it
  does not train a predictor, call a model, or fetch data over the network.
  Built-in fixtures are synthetic; all gate thresholds are placeholders that
  require real-data calibration, and a PASS on the fixture only proves the
  pipeline runs end to end. SIGReg results are a collapse reference and never
  substitute for the prediction-gain gate.
- P9 is a synthetic linear Ridge dynamics-shift toy: no neural encoder, no real
  embeddings, no latent JEPA training, and no real environment. TTT adapts
  only a linear readout through online sufficient statistics; the oracle is
  in-sample and not deployable. The OOD gate is residual-based and evaluated
  only in this synthetic setup. It is not planning, not control, and does not
  execute a closed loop.
- P9b's MLP is a one-hidden-layer NumPy toy trained on the same synthetic P9
  stream; TTT updates all MLP weights one row at a time with Adam. It is not a
  JEPA encoder, not trained on observations, and its better numbers in this
  toy are not evidence about real dynamics. The in-sample MLP oracle is not
  deployable.
- P9c only recalibrates the residual threshold on the synthetic P9/P9b stream;
  AUROC is unchanged by design (rank statistic), LOEO thresholds are estimated
  from a small number of synthetic source environments, and the near-nominal
  control flag rate does not establish real-data OOD calibration.
- P10 uses a synthetic fixed random observation projection, a tiny hand-written
  encoder/predictor, and a linear ridge decoder; it is not a real JEPA encoder
  or real observation stream. Its readout/predictor TTT updates only the
  predictor (encoder and target encoder stay frozen); the direct observation
  MLP is a strong toy baseline, and P10's positive gap there is an honest
  negative result, not evidence that representation TTT never helps.
- P10b's decoder floor uses the true target embedding and a frozen source target
  encoder; it is a diagnostic lower bound, not a deployable prediction. The
  small encoder and 600-row source pool mean the conclusion "decoder floor is
  the bottleneck" is limited to this toy configuration, not a general claim
  about representation learning.
- P10c changes only z_dim (8→16); latent MSE is not comparable across arms
  because the target embedding space changes, so floors and observation MSE are
  the primary readouts. The encoder remains a 600-row synthetic toy; no
  real-data conclusion follows.
- P10g adds online encoder updates to predictor-TTT at the P10 defaults; the
  arm is worse than predictor-TTT on shift 0.6 and the control, so this encoder
  adaptation does not close the gap. It is the last single-factor suspect tried
  in this toy; synthetic only.
- P10f fixes z_dim=32 and repeats the two readout-loss arms: observation-aligned
  readout is worse than latent-loss at z=32 (0.1068 vs 0.0717 on shift 0.6), so
  the P10e fix does not transfer; capacity and loss space interact. The best-
  known config still loses to the direct observation baseline; synthetic only.
- P10e changes only the readout-TTT loss (latent MSE vs observation MSE through
  the source-fit decoder) at the P10 z_dim=8 setting; it halves the gap but
  still loses to the direct observation MLP-TTT. The combination with z=32 was
  not run here, and no real-data or real-JEPA claim follows.
- P10d closes the capacity sweep at z_dim=32 (16→32, same runner, continuity
  against P10c enforced by --p10c-json). The floor drops well below the direct
  baseline, and the readout observation MSE still loses on shift 0.6 while
  tying under the control; the residual gap is attributed to the online
  readout/predictor adaptation rather than decoder capacity, as a diagnostic
  result in this toy only. No reconstruction auxiliary loss or encoder online
  adaptation was tested, and no real JEPA/data claim follows.
- P9 shift sweep only repeats the P9 synthetic protocol at several shift
  values; its monotone dose-response is a property of this generator, not a
  general law. The P9 real-stream gate consumes only pre-computed JSONL
  vectors, never embeds text, and its built-in fixture is synthetic: a PASS on
  the fixture proves the pipeline runs, not that a real deployment is adapted
  or safe. All thresholds are teaching/CI placeholders that need calibration.
  The `calibration=loeo` option is tested only on the synthetic fixture (2
  source environments) and has not been run on real streams; when source_cal
  covers <2 source environments (or an exclusion empties the training pool) it
  blocks rather than silently falling back to pooled.
- P2b rollout is **teacher-forced**: the recorded action sequence is supplied
  at every step. It predicts dynamics given an action sequence; it does not
  select actions, plan autonomously, control the Agent, or execute a closed
  loop. The one-hot encoder cannot generalize to an unseen action/tool
  category: that block is all-zero at test time and the unseen category's own
  transition effect cannot be recovered. Residual signal may remain through
  other correlated blocks; the unseen-block component loss is the reported
  boundary.

### P2b teacher-forced semantics and unseen-category boundary

- **Teacher-forced rollout**: state autoregresses from the predictor, but the
  action at each hop comes from the recorded trajectory. This evaluates the
  learned transition dynamics conditioned on a known action sequence only.
- **Candidate bank / positive index (mh@5)**: the bank is all recorded test
  `state_after` vectors; the positive index is the flat index of that hop's
  recorded target step in the bank.
- **Bootstrap**: primary unit is the whole trajectory (`unit="trajectory"`);
  steps inside a trajectory are correlated. A row-level bootstrap is included
  only as an auxiliary, explicitly labeled `row_auxiliary`.
- **Held-out splits**: `held_out_action` removes one action name from the
  training vocabulary; `unseen_tool` removes one tool name. The unseen block
  is all-zero at test time; the action-conditioned model falling back toward
  the state-only baseline on these splits is an expected coverage boundary,
  reported honestly rather than masked.

### Blockers — what the user must supply to move beyond the demo

| To do this | Provide |
|---|---|
| Real P0 audit | JSONL/NPZ of real frozen embeddings with `group_id` and `timestamp`; confirm source features exclude future fields. |
| Real P1 evaluation | Real state/next-state vectors and action/tool/relation labels; fixed action space vocabulary. |
| Real P2 rollout | Real multi-step trajectory JSONL with per-step state/state_after and trajectory success labels; enough trajectories for group split. |
| Real P2b evaluation | Real trajectory steps with `action{name,tool,relation_type}`; a fixed action/tool vocabulary; held-out action and held-out tool samples; recorded action sequence for teacher-forced rollout. |
| Real P3 shadow run | Recorded candidate actions, model version, predicted risk/uncertainty, post-hoc failure class and recovery; a held-out OOD sample set. |
| Real P4 closed loop | Task distribution, budget and safety threshold, per-arm per-task rows across multiple seeds and a group/time holdout; safety gate telemetry. |
| Real-scale P5 JEPA | Real frozen embeddings or raw patches/frames; a neural encoder and target encoder at scale; GPU training budget; action-conditioned predictor; held-out action/task splits; evaluation against frozen base representations. |
| Real-scale P6 SIGReg | Real image/video patches or frozen embeddings; a large encoder; official SIGReg/JEPA training stack; GPU budget; distribution targets matched at scale; collapse and linear-probe evaluation on real benchmarks. |
| Real P7 trajectory ingestion | Offline JSONL with pre-computed state/next-state vectors (fixed dimension), recorded action/tool names, trajectory ids and optional timestamps/labels; scrubbed of prompts, identifiers, and secrets; enough trajectories for group split. No raw text-only observations or live model inference are consumed. |
| Real P8 gate review | P7 JSONL records plus P7 metrics JSON (baselines, trajectory bootstrap, unseen counts); a calibrated threshold config reflecting the real task; enough held-out trajectories for a meaningful trajectory-level CI. Default placeholders must not be quoted as validated standards. |
| Real P9/P9b TTT/OOD evaluation | Four-role P9-stream JSONL (`source_train` / `source_cal` / `target_stream` / `target_eval`; see §3.6) with pre-computed state/next-state vectors, actions, trajectory/session ids, environment ids, and a clear source-vs-target shift label; disjoint trajectories/envs across roles; scrubbed of secrets and identifiers; a real JEPA encoder/predictor plus replay-buffer and update hyperparameters to replace the Ridge/MLP toys. |

Missing items (GPU, model weights, real simulator, cluster) are out of scope
for this offline package and must be added in a separate training/deployment
project.

## 8. Safety and reproducibility

- Every random process accepts a `seed`; reports record seed, n, dim, split
  mode, and timestamp.
- Empty candidate/empty test sets return NaN and are annotated in the
  report; variance_ratio returns NaN near zero denominator; group bootstrap
  resamples whole groups.
- The package never writes outside `outputs/` (and its own source tree); it
  does not contact external services or submit code remotely.
