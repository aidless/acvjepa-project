【合成实验】本报告全部数据由 atb 包内合成器生成；不代表真实 Agent 轨迹、真实嵌入或已训练的 JEPA 模型。指标仅用于验证离线评测管线与基线行为。

- Stage: p6_sigreg
- Config tag: held_out_action_toy
- Timestamp: 20261227-221615
- Seed: 60
- JSON artifact: `p6_sigreg_held_out_action_toy_20261227-221615.json`

---
【合成玩具实验】本报告由 atb 包内合成数据与手写 NumPy 小模型生成；SIGReg 为小规模教学近似复现，不是官方 PyTorch 实现，不代表 ImageNet 或真实视觉结果，也不构成真实 Agent 世界模型训练。指标仅用于验证离线训练管线、正则对照与基线行为。

## P6 SIGReg 防坍塌玩具实验结果（合成）

- experiment_kind=`synthetic_toy_sigreg`  mode=`held_out_action`  seeds=[60, 61, 62]
- n_data=2048 s_dim=8 a_dim=4 o_dim=48 z_dim=12 hidden=32
- projections S=24  grid=17 points over [-5.0, 5.0]  target=`exp(-0.5 t^2) standard Gaussian characteristic function`
- head_enabled=True  steps=300 batch=256 lr=0.001 sigreg_w=1.0
- teacher_forced=not_applicable  closed_loop=False
- 语义：Offline self-supervised embedding regularizer comparison; no action is selected by the model, no control signal is issued, and no closed-loop episode is executed.
- 训练耗时：10.3465 s

### 正则对照（跨 seed mean/std）

| Variant | Objective | train_loss_tail | MSE | cosine | var_ratio | eff_rank | probe_r2 | reg_value |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| none | none | 0.1954 | 0.3294 | 0.3812 | 3.4288 | 3.5068 | 0.6615 | 0.0000 |
| vicreg | vicreg | 2.5213 | 0.6251 | 0.3245 | 3.3660 | 3.8794 | 0.5951 | 2.1959 |
| sigreg | sigreg | 0.0306 | 1.4347 | -0.0200 | 2.7416 | 5.1152 | 0.7211 | 0.0306 |
| sigreg_pred | sigreg_pred | 0.2331 | 0.3107 | 0.4047 | 2.8882 | 4.8581 | 0.7039 | 0.0332 |

### SIGReg 口径

- Projection: random D×S matrix with unit-norm columns; Y = Z @ A.
- ECF: ecf[s,j] = mean_n exp(i y_ns t_j); loss = (1/S) Σ_s Σ_j w_j |ecf_sj − φ_j|² with trapezoid weights.
- Analytic gradient: dL/dy from c/s derivatives; dZ = dY @ A.T (finite-difference consistency tested in `tests/test_p6.py`).
- **reg_value**: SIGReg loss for `sigreg` / `sigreg_pred`; VICReg var+cov total for `vicreg`; 0 for `none`.

- 激活边界：Encoder uses a bounded tanh activation, whose embedding cannot match an unbounded N(0,1) distribution exactly. The optional unbounded linear head produces the SIGReg embedding when --head is set; without the head, SIGReg matches a bounded tanh marginal rather than a standard Gaussian.

### 动作留出边界

- Held-out action: the unseen action's one-hot row is all-zero at test time. Lower action-conditioned performance on this split is a coverage boundary, not a SIGReg or encoder failure.

### 解读

- SIGReg matches the Gaussian characteristic function on S random unit projections; it is not a variance/covariance regularizer.
- The sigreg_pred variant keeps prediction MSE as the main objective and adds SIGReg as an embedding regularizer.
- VICReg comparison uses separate variance hinge and covariance decorrelation terms.
- Embedded variance ratio and effective rank report collapse symptoms; probe R² reports how recoverable the latent state remains.
- Toy NumPy approximation; not the official PyTorch SIGReg/JEPA implementation.
