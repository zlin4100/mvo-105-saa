# V3 再平衡业务规则文档（仅 σ 触发｜最小改动降 σ）

> 适用范围：MVO-SAA V3（多层硬约束体系 + 可降级收益下限 + 分档商品下限）
> 触发条件：**只使用组合年化波动率 σ 是否超标**
> 执行动作：触发后采用**“最小改动（最小换手）”**将 σ 拉回目标区间，同时满足 V3 既有硬约束与商品分档规则。

---

## 1. 关键定义（V3 既有规则复用）

### 1.1 组合年化波动率（Ex-ante）

* 资产顺序固定为：`[CASH, BOND, EQUITY, COMMODITY]`
* 使用 V3 年化协方差矩阵 Σ（固定）计算：
  [
  \sigma(w)=\sqrt{w^\top \Sigma w}
  ]

### 1.2 波动率上限 sigma_cap（硬上限）

V3 已定义：
[
\sigma_{cap}=\sigma_{stage_max}(stage)\times m_{risk}(risk)
]

**阶段上限表（sigma_stage_max）**

| 人生阶段  | sigma_stage_max |
| ----- | --------------: |
| 刚毕业   |             16% |
| 单身青年  |             15% |
| 二人世界  |             14% |
| 小孩学前  |             14% |
| 小孩成年前 |             14% |
| 子女成年  |             12% |
| 退休    |             10% |

**风险乘数表（m_risk）**

| 风险等级 | m_risk |
| ---- | -----: |
| C1   |   0.10 |
| C2   |   0.15 |
| C3   |   0.80 |
| C4   |   1.00 |
| C5   |   1.00 |

---

## 2. 再平衡触发规则（只看 σ）

### 2.1 带宽走廊（Volatility Corridor）

为避免贴边频繁触发，在 `sigma_cap` 外套一圈**带宽 eps_vol**：

* **安全区（Green）**：`σ(w) ≤ sigma_cap + eps_vol` → 不触发
* **触发区（Red）**：`σ(w) > sigma_cap + eps_vol` → **触发再平衡**

> 注：这里刻意不做“黄区预警”，因为你要求“只用 σ 超标做触发”。需要的话可在日志里记录“贴边”但不交易。

### 2.2 eps_vol（带宽）具体取值：自适应 + 上下限

为兼容 C1/C2 极低 cap（例如 1%～2%）与 C4/C5 较高 cap（14%～16%），采用：

[
\text{eps_vol}=\text{clip}\Big(0.05\times\sigma_{cap},\ 0.10%,\ 0.50%\Big)
]

* `0.05 × sigma_cap`：相对带宽（cap 越大允许越宽）
* 下限 `0.10%`：防止 cap 很小时带宽太窄导致“抖动触发”
* 上限 `0.50%`：防止 cap 很大时带宽过宽导致风险超标太久不动

### 2.3 触发后的“退出条件”（滞回，防止来回调仓）

触发后，只有当满足以下条件才认为“风险已修复”，退出触发态：

* **退出阈值**：`σ(w_new) ≤ sigma_cap - eps_release`
* 建议：`eps_release = eps_vol`（最简、对称滞回）

---

## 3. 触发后的目标点（最小改动降 σ）

### 3.1 目标波动率（sigma_target）

触发后不建议“刚压到 cap”，否则容易再次贴边触发。目标设为：

[
\sigma_{target}= \sigma_{cap}-\text{eps_release}
]

### 3.2 执行原则

* **目标**：把 σ 从 `> sigma_cap + eps_vol` 拉回到 `≤ sigma_target`
* **策略**：在满足 V3 既有约束前提下，**最小化换手/偏离**（最小改动）

---

## 4. 最小改动（最小换手）降 σ：优化问题定义

触发当期的当前权重为 `w0`，求新的权重 `w`：

### 4.1 优化目标（两选一，推荐 L2 更稳定）

**推荐目标（L2 最小改动）**
[
\min_w \ |w-w_0|_2^2
]

（可选）**最小换手（L1）**
[
\min_w \ \sum_i |w_i-w_{0,i}|
]

### 4.2 约束条件（必须满足）

1. **预算约束**：`sum(w)=1`，`w_i ≥ 0`
2. **波动率目标**（核心）：
   [
   w^\top \Sigma w \le \sigma_{target}^2
   ]
3. **V3 现金下限（硬约束）**：`w[CASH] ≥ cash_min_stage[stage]`
4. **V3 风险资产上限（硬约束）**：`w[EQUITY]+w[COMMODITY] ≤ risk_asset_max(stage,risk,need)`
5. **V3 Commodity 分档规则（保持一致）**：

* `cmd_rule=hard`：`w[COMMODITY] ≥ 5%`
* `cmd_rule=soft`：允许低于 5% 但要按 V3 的 slack/惩罚机制（如果你希望再平衡也保持“纯最小改动”，可在再平衡阶段直接把 soft 当成 off；但默认建议与 V3 保持一致）
* `cmd_rule=off`：无商品下限

> 备注：你虽然“触发只看 σ”，但**执行结果仍必须合规**，否则调仓会把组合带到 V3 不允许的区域。

### 4.3 调整方向的业务直觉（便于解释）

当 σ 超标，最小改动通常意味着：

* **优先下调风险贡献最大的资产**：EQUITY（通常对 σ 贡献最大）
* 其次调整 COMMODITY（视 cmd_rule 是否允许）
* 增配 BOND / CASH（受现金下限与风险资产上限共同约束）

---

## 5. 运行频率与计算口径（不增加额外触发指标）

* **评估频率建议**：每周/每月评估一次 `σ(w0)`（不引入任何其它触发维度）
* **触发判定**：只比较 `σ(w0)` 与 `sigma_cap + eps_vol`
* **日志字段**（强烈建议保留，方便复盘与对外解释）：

  * `sigma_cap, eps_vol, eps_release, sigma_before, sigma_target, sigma_after`
  * `turnover = 0.5 * sum(|w-w0|)`（衡量“最小改动”是否真的小）
  * `cmd_rule, stage, risk, need`

---

## 6. 案例讲解（示意，重点看阈值与决策逻辑）

> 说明：下面权重变化不依赖具体 Σ 的数值推算，目的是演示“阈值怎么定、何时触发、目标点是什么、为何是最小改动”。

### 案例 1：C1 / 退休（极低 cap，带宽由下限接管）

* stage=退休：`sigma_stage_max=10%`
* risk=C1：`m_risk=0.10`
* **sigma_cap = 10%×0.10 = 1.0%**
* eps_vol = clip(0.05×1.0%=0.05%, 0.10%, 0.50%) = **0.10%**
* **触发线**：`1.0% + 0.10% = 1.10%`
* 若当前 `σ(w0)=1.18%` → **触发**
* eps_release=0.10% → **sigma_target = 1.0% - 0.10% = 0.90%**
* 执行动作（最小改动降 σ）：

  * 小幅降低 EQUITY（或清零，如果本来就不该有）
  * 增加 BOND / CASH（同时满足 `cash_min_stage=12%`）
* 结果：`σ(w_new) ≤ 0.90%`，退出触发态

**对外解释话术**：
“该客户是 C1 退休，策略允许的年化波动上限仅 1%。由于市场波动导致组合预期波动升至 1.18%（超过 1.10% 触发线），系统执行最小换手调整，将组合波动拉回 0.90% 的安全区。”

---

### 案例 2：C3 / 刚毕业（中高 cap，带宽受上限约束）

* stage=刚毕业：`sigma_stage_max=16%`
* risk=C3：`m_risk=0.80`
* **sigma_cap = 16%×0.80 = 12.8%**
* eps_vol = clip(0.05×12.8%=0.64%, 0.10%, 0.50%) = **0.50%（上限）**
* **触发线**：`12.8% + 0.5% = 13.3%`
* 若当前 `σ(w0)=13.6%` → **触发**
* sigma_target = `12.8% - 0.5% = 12.3%`
* 执行动作（最小改动降 σ）：

  * 只需轻微下调 EQUITY（例如 -2%~-5%），转到 BOND
  * 若 cmd_rule=hard（C3 且 need∈增值/传承），仍需保持 COMMODITY≥5%
* 结果：用很小换手把 σ 拉回 12.3% 以下

---

### 案例 3：C4 / 小孩学前 / 增值（商品 hard，调整空间被约束）

* stage=小孩学前：`sigma_stage_max=14%`
* risk=C4：`m_risk=1.00`
* **sigma_cap=14%**
* eps_vol = clip(0.05×14%=0.70%, 0.10%, 0.50%) = **0.50%**
* 触发线：`14.5%`
* 若 `σ(w0)=14.9%` → **触发**
* sigma_target：`13.5%`
* 由于 need=增值 且 risk=C4 → `cmd_rule=hard`，COMMODITY 不能低于 5%
* 最小改动解通常是：

  * 主要减 EQUITY（风险贡献最大）
  * BOND/CASH 增配
  * COMMODITY 保持 ≥5% 不动或小幅调整
* 结果：在“商品下限不放松”的前提下完成降 σ

---

## 7. 落地检查清单（防止规则漂移）

1. 计算顺序固定：`[CASH,BOND,EQUITY,COMMODITY]`
2. 触发只看：`σ(w0) > sigma_cap + eps_vol`
3. 目标只看：`σ(w_new) ≤ sigma_cap - eps_release`
4. 再平衡求解必须同时满足 V3 的硬约束（现金下限、风险资产上限、商品分档）
5. 每次调仓输出：`sigma_before / cap / eps / sigma_target / sigma_after / turnover`

---

如果你希望我把这份文档进一步“可直接对接代码”，我可以按你现有的 `mvo_saa_v3.py` 结构补齐：

* `compute_sigma_cap(stage,risk)`
* `compute_eps_vol(sigma_cap)`
* `should_rebalance(sigma_now, cap, eps)`
* `solve_min_turnover_to_sigma_target(w0, Sigma, sigma_target, constraints...)`（cvxpy 版本约束写法）
