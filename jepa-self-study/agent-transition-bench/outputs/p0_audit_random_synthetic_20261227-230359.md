【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p0_audit
- Config tag: random_synthetic
- Timestamp: 20261227-230359
- Seed: 42
- JSON artifact: `p0_audit_random_synthetic_20261227-230359.json`

---
## P0 基线审计结果（合成）

- n_total=400  n_train=320  n_test=80  dim=32
- split=`random`  test_ratio=0.2  seed=42
- knn_k=10  ridge_alpha=1.0  bootstrap=1000

### 原始空间

| Method | cos_mean | cos_std | variance_ratio | hit@5 | diff vs global_mean | CI95 low | CI95 high | CI crosses 0 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| identity | 0.9858 | 0.0034 | 1.0001 | 0.0375 | -0.0070 | -0.0074 | -0.0066 | no |
| global_mean | 0.9928 | 0.0018 | 0.9875 | 0.0625 | 0.0000 | 0.0000 | 0.0000 | yes |
| source_knn_mean | 0.9920 | 0.0022 | 0.9849 | 0.0750 | -0.0008 | -0.0009 | -0.0007 | no |
| ridge | 0.9920 | 0.0021 | 0.9876 | 0.0875 | -0.0008 | -0.0010 | -0.0007 | no |

### 标准化空间

| Method | cos_mean | cos_std | variance_ratio | hit@5 | diff vs global_mean | CI95 low | CI95 high | CI crosses 0 |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| identity | -0.0144 | 0.1753 | 0.9407 | 0.0375 | -0.0135 | -0.0448 | 0.0187 | yes |
| global_mean | -0.0009 | 0.0068 | 0.0000 | 0.0625 | 0.0000 | 0.0000 | 0.0000 | yes |
| source_knn_mean | 0.0015 | 0.1866 | 0.0976 | 0.0500 | 0.0024 | -0.0251 | 0.0296 | yes |
| ridge | -0.0066 | 0.1705 | 0.1046 | 0.0375 | -0.0057 | -0.0445 | 0.0308 | yes |

### 门禁提示

- Increment over global_mean is supported only when the paired 95% CI does not cross 0.
- Random row split is a smoke test; formal generalization claims need group or time split.
- Cosine / variance ratio are process metrics; downstream retrieval or task success are primary.
