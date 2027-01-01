# P7 Real Trajectory Ingestion Guide (offline, NumPy-only)

This guide explains how to bring your own offline Agent trajectories into the
`atb` package without network access, external model calls, or uploading any
data. The built-in fixture and templates are synthetic; they are not real
trajectories.

## 1. Export trajectories to JSONL

Export one transition / step per line. Keep the original trajectory
identifier, step index, timestamp, recorded action and tool, and any success
/ reward label. Do not paste prompts, system messages, or tokens into the
export before step 8.

```
line 1: {"trajectory_id":"run_a","step":0,"timestamp":"...","state_vector":[...],"next_state_vector":[...],"action":"search","tool":"web","success":true,"reward":0.4}
line 2: {"trajectory_id":"run_a","step":1,...}
```

Field aliases and types are listed in
`templates/REAL_TRAJECTORY_SCHEMA.md`.

## 2. Map your fields to the schema

| Your column | Map to |
|---|---|
| Session / run / episode id | `trajectory_id` (or `session_id`, `group_id`) |
| State / observation / cached embedding | `state_vector` (or `embedding`, `state`, `observation`) |
| State after the action | `next_state_vector` (or `next_state`, `state_after`, `target`) |
| Agent action / intent | `action` (or `action_name`, `name`) |
| Tool / function invoked | `tool` (or `tool_name`) |
| Timestamp / wall-clock | `timestamp` (or `time`, `ts`) |
| Outcome flag | `success` (or `outcome`) |
| Scalar score | `reward` |

## 3. Prepare vectors offline (no model inference here)

P7 consumes pre-computed numeric vectors only. Produce the embedding columns
in your own offline pipeline (frozen feature extractor, cached retrieval
result, logged representation, etc.) and write them as JSON number arrays.

* If your export contains only text observations and no vectors, P7 rejects
  those rows with `text_only_no_vector` / `missing_state_vector` and raises
  `NO_PRECOMPUTED_VECTOR` when nothing usable remains. It will not call an
  external model and will not run local inference to synthesize embeddings.
* Keep one fixed dimension across all accepted rows; mix-ups are reported as
  `dimension_mismatch`.

## 4. Validate and inspect the parsed dataset

```bash
# Fixture smoke run (synthetic, clearly marked non-real)
python3 -m atb.p7_real_trajectory --fixture --mode group --out-dir outputs

# Your offline JSONL (no network, no upload)
python3 -m atb.p7_real_trajectory --input path/to/trajectories.jsonl \
    --mode group --seeds 3 --test-ratio 0.25 --out-dir outputs
```

The report's `data_summary` lists: number of trajectories, vector rows,
label-only rows, dropped rows and reasons, vector dimension, action/tool
vocabulary size, unseen-category counts, and missing-field statistics.

## 5. Choose a split

* `--mode group` (default): whole trajectories stay on one side; prevents
  steps from the same episode leaking into test.
* `--mode time`: rows sorted by timestamp / step; the latest rows form test.
  This mode may split a trajectory across sides; the report flags
  `trajectories_may_be_split=true`.

```bash
python3 -m atb.p7_real_trajectory --input path/to/trajectories.jsonl --mode time --out-dir outputs
```

## 6. Training / evaluation scope

* Single-step baselines: global mean, identity, state-only Ridge / kNN,
  action-conditioned Ridge / kNN; metrics MSE, cosine, hit@5 against the test
  target-vector bank.
* Teacher-forced rollout: recorded actions are fed step by step; the state
  autoregresses. This is `teacher_forced=true`, `closed_loop=false` — not
  autonomous planning or closed-loop control.
* The action one-hot vocabulary is fitted on training trajectories only.
  Unseen test action / tool categories produce an all-zero block and are
  counted in `test_unseen_action_count` / `test_unseen_tool_count`; P7 never
  invents an unseen category.
* If the dataset has scalar `success` / `reward` but no vectors, P7 reports
  success rate, reward distribution, and per-tool success rate only
  (`world_model_trained=false`). It does not claim a state world model.

## 6b. Optional mini JEPA bridge (`--train-neural-jepa`)

The P7 CLI can reuse the P5 NumPy encoder / EMA target / action-conditioned
predictor on the cached P7 transition vectors. It keeps the same group or time
split, so a trajectory never crosses train/test; action features stay
train-only one-hot with unseen categories recorded as all-zero blocks.

Prerequisites for training to run:

* State and next-state vectors present for both splits (fixed dimension).
* At least 4 training rows and 2 test rows; vector dimension ≥ 2.
* Action/tool names available (missing action names still encode to the
  `none` one-hot block).

When a prerequisite is missing the neural path skips **without crashing** and
reports a structured state: `neural.enabled=false`, `neural.reason_code`, and
`neural.metrics=null` (no fabricated zeros):

| Reason code | Meaning |
|---|---|
| `NEURAL_DISABLED_BY_FLAG` | Flag not passed; Ridge baselines are the primary evaluation. |
| `LABEL_ONLY_NO_VECTOR` | Scalar labels only; no state vectors; no world model trained. |
| `INSUFFICIENT_TRAIN_ROWS` | Training rows below the minimum for a mini encoder. |
| `INSUFFICIENT_TEST_ROWS` | Test rows below the minimum for evaluation. |
| `DIMENSION_TOO_SMALL` | Vector dimension below the encoder minimum. |
| `TRAINING_ERROR` | Training raised an exception; metrics are null with the error recorded. |

Reported metrics mirror P5: `train_loss_tail`, `mse`, `cosine`,
`var_ratio`, `eff_rank`, `probe_r2`, `hit_at_5`, aggregated mean±std across
seeds. This mini model is an offline pipeline check on cached vectors; it is
not a real Agent world model, does not select actions, and does not run a
closed-loop episode.

```bash
python3 -m atb.p7_real_trajectory --input path/to/trajectories.jsonl \
    --train-neural-jepa --seeds 2 --neural-steps 150 --out-dir outputs
```

## 7. Read the results honestly

* Ridge metrics describe the logged transitions under teacher forcing; they
  do not measure open-loop task success of a deployed Agent.
* Fixture outputs carry `data_source="built_in_fixture"` and `synthetic=true`;
  do not quote them as real-system performance.
* Real-file outputs carry `data_source="user_provided_file"`, `synthetic=false`,
  `closed_loop=false`, and the same teacher-forced boundary note.

## 8. Privacy and key scrubbing before any export

1. Remove prompts, user content, conversation transcripts, and personal
   identifiers unless required for the study; keep trajectory ids opaque.
2. Scan params and result fields for secrets: API keys, tokens, passwords,
   session cookies, bearer headers, private URLs.
3. Do not write keys into any vector, action params, tool result, or metadata
   column; rotate anything that already leaked.
4. Stay offline: this package makes no network requests. Do not upload the
   exported JSONL to any service; share only aggregated metrics and stripped
   summaries.

## 9. P8 real vector evaluation gate

The P8 gate audits a P7 evaluation offline and returns a pass/block decision
plus per-check evidence. It consumes the same JSONL records and the P7 metrics
JSON; optional P5 neural and P6 SIGReg results are recorded as references only.

```bash
# Built-in synthetic fixture (clearly marked; not real trajectory results)
python3 -m atb.p8_real_vector_gate --fixture --out-dir outputs

# Real records + P7 metrics JSON; optional threshold config override
python3 -m atb.p8_real_vector_gate --data path/to/trajectories.jsonl \
    --metrics outputs/p7_real_trajectory_group_*.json \
    --config templates/gate_config.example.json --out-dir outputs
```

### 9.1 Check families

1. **Data and split blockers (BLOCK)**: required fields, finite vectors,
   dimension consistency, duplicate `(trajectory_id, step)`, missing next
   state, train/test trajectory overlap, optional time order, minimum rows /
   trajectories.
2. **Vector health (BLOCK or WARN per config)**: state spread, effective rank
   (participation ratio), mean off-diagonal cosine, near-duplicate ratio.
3. **Prediction validity**: required baselines present; finite main metrics;
   action-conditioned gain over state-only judged by a trajectory-level paired
   bootstrap (whole trajectories resampled; row-level is auxiliary only).
   Too few trajectories or a CI crossing zero → `INCONCLUSIVE`, never `PASS`.
4. **Action / tool coverage**: unseen action/tool ratios and all-zero one-hot
   ratio; unseen categories are marked explicitly rather than treated as normal.

### 9.2 Reading the report

* `gate.json` carries `overall_status`, `exit_code`, `checks`, `meta`, and the
  merged `config_used`. Each check has `id / name / status / severity / measured
  / threshold / evidence / remediation`.
* Status precedence: `BLOCK` > `FAIL` > `WARN` / `INCONCLUSIVE` > `PASS`.
  Exit codes: PASS=0, WARN=0 (flagged in the report), FAIL=1, BLOCKED=2.
* Missing optional inputs (neural JEPA, SIGReg) produce `SKIP`; no metric is
  fabricated. SIGReg is a collapse reference and does not replace the
  prediction-gain gate.
* **Threshold honesty**: all default thresholds are teaching / CI placeholders
  to be calibrated against real data and the task; they are not universal
  scientific standards. Do not quote a fixture `PASS` as evidence of real
  generalization.

## CLI reference

```text
--input PATH          offline JSONL trajectory file
--fixture             use the built-in synthetic fixture (not real data)
--mode {group,time}   trajectory-safe split (default group) or time split
--test-ratio FLOAT    held-out fraction
--seeds INT [INT ...] split / bootstrap seeds; aggregate mean ± std
--ridge-alpha FLOAT   Ridge regularization
--knn-k INT           kNN neighborhood size
--horizon INT         teacher-forced rollout max horizon
--bootstrap INT       paired trajectory-level bootstrap resamples
--out-dir PATH        report output directory
--tag TEXT            report filename tag
```

### P8 gate CLI

```text
--data PATH       offline JSONL or NPZ trajectory records
--metrics PATH    P7 / P5 / P6 metrics JSON (optional; missing checks SKIP)
--config PATH     gate threshold config JSON (optional; defaults in code)
--fixture         built-in synthetic fixture (not real data)
--out-dir PATH    report output directory
--tag TEXT        report filename tag
```
