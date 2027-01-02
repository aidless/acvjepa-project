# P7 Real Trajectory JSONL Schema

One JSON object per line (JSONL). Every line describes one transition / step
of an Agent trajectory. All vector fields must be pre-computed offline; this
package does not embed text, does not call external models, and does not run
local inference.

## Required fields

| Role | Accepted aliases | Type / rule |
|---|---|---|
| Trajectory id | `trajectory_id`, `traj_id`, `session_id`, `group_id` | Non-empty string; whole trajectory kept on one split side in group mode. |
| State / observation vector | `state_vector`, `observation_vector`, `embedding`, `state`, `observation`, `source` | 1-D finite numeric array; dimension constant across all accepted rows. |
| Next-state vector | `next_state_vector`, `next_observation_vector`, `next_state`, `next_observation`, `state_after`, `target` | 1-D finite numeric array; same dimension as the state vector. |

## Optional fields

| Role | Accepted aliases | Rule |
|---|---|---|
| Step index | `step`, `index`, `t`, `step_index` | Integer; used for ordering inside a trajectory. |
| Timestamp | `timestamp`, `time`, `ts` | String; used by time split. |
| Action name | `action`, `action_name`, `name` | String; one-hot vocabulary fitted on training trajectories only. |
| Tool name | `tool`, `tool_name` | String; unseen at test time → all-zero block, counted explicitly. |
| Relation type | `relation_type`, `relation` | String; third one-hot block. |
| Action / tool params | `action_params`, `tool_params`, `params` | JSON object; carried in the record, not vectorized by P7. |
| Tool result | `tool_result`, `result` | String; carried for audit only. |
| Error | `error` | String; carried for audit only. |
| Success / outcome | `success`, `outcome` | Boolean, 0/1, or `true/false/yes/no/success/failed` string. |
| Reward | `reward` | Finite number. |

## Validation rules

* A row must be a JSON object; a malformed line is recorded as `bad_json`.
* Missing trajectory id → dropped with reason `missing_trajectory_id`.
* Missing state vector → `missing_state_vector`; plain-text observation →
  `text_only_no_vector` (this package never embeds text).
* Missing next-state vector → `missing_next_vector`.
* Non-numeric, non-1-D, or non-finite vector → `vector_not_numeric`.
* State / next dimension mismatch, or inconsistent dimension across rows →
  `dimension_mismatch`.
* Rejected rows are listed in the report with line number, reason, and detail;
  parsing never crashes on a bad line and never silently skips one.

## Label-only rows

Rows carrying only `success` / `reward` (no vector) are retained for label
statistics: success rate, reward distribution, per-tool success rate. No state
transition model or world model is trained from such rows, and the report says
so explicitly.

## Minimal shape

```json
{"trajectory_id":"t1","step":0,"timestamp":"2026-12-27T09:00:00Z",
 "state_vector":[0.1,-0.2,0.3],"next_state_vector":[0.2,-0.1,0.1],
 "action":"search","tool":"web","success":true,"reward":0.4}
```

See `templates/real_trajectory_example.jsonl` for a full minimal example that
also demonstrates recorded bad rows.
