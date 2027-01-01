【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p0_audit
- Config tag: group_synthetic
- Timestamp: 20261227-221538
- Seed: 42
- JSON artifact: `p0_audit_group_synthetic_20261227-221538.json`

---
## P0 基线审计结果（合成）

- n_total=400  n_train=320  n_test=80  dim=32
- split=`group`  test_ratio=0.2  seed=42
- knn_k=10  ridge_alpha=1.0  bootstrap=1000

### 原始空间

| Method | cos_mean | cos_std | variance_ratio | hit@5 | diff vs global_mean | CI95 low | CI95 high | CI crosses 0 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| identity | 0.9863 | 0.0030 | 0.9872 | 0.0875 | -0.0068 | -0.0072 | -0.0064 | no |
| global_mean | 0.9931 | 0.0014 | 0.9821 | 0.0625 | 0.0000 | 0.0000 | 0.0000 | yes |
| source_knn_mean | 0.9925 | 0.0016 | 0.9813 | 0.0875 | -0.0007 | -0.0008 | -0.0005 | no |
| ridge | 0.9925 | 0.0016 | 0.9828 | 0.0750 | -0.0007 | -0.0008 | -0.0005 | no |

### 标准化空间

| Method | cos_mean | cos_std | variance_ratio | hit@5 | diff vs global_mean | CI95 low | CI95 high | CI crosses 0 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| identity | 0.0080 | 0.1762 | 0.9954 | 0.0875 | 0.0083 | -0.0197 | 0.0308 | yes |
| global_mean | -0.0002 | 0.0071 | 0.0000 | 0.0625 | 0.0000 | 0.0000 | 0.0000 | yes |
| source_knn_mean | 0.0009 | 0.1677 | 0.0950 | 0.0625 | 0.0011 | -0.0356 | 0.0337 | yes |
| ridge | 0.0259 | 0.1920 | 0.1107 | 0.1250 | 0.0261 | -0.0146 | 0.0721 | yes |

### 门禁提示

- Increment over global_mean is supported only when the paired 95% CI does not cross 0.
- Random row split is a smoke test; formal generalization claims need group or time split.
- Cosine / variance ratio are process metrics; downstream retrieval or task success are primary.
