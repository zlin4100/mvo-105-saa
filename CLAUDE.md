# CLAUDE.md

## Project Overview

MVO-105 SAA Integer Weights Generator — a financial optimization system that generates 105 Strategic Asset Allocation (SAA) configurations using Mean-Variance Optimization (MVO). Produces integer-weight portfolios across 4 asset classes (Cash, Bond, Equity, Commodity) for every combination of 5 risk levels × 7 life stages × 3 financial needs.

Three versions coexist independently:
- **V1 (`mvo_saa.py`)** — life-stage constraints via asset-level bounds (cash_min, bond_min, risk_cap, com_cap)
- **V2 (`mvo_saa_v2.py`)** — life-stage constraints via portfolio volatility target ranges (σ_min ~ σ_max)
- **V3 (`mvo_saa_v3.py`)** — enhanced constraints (cash floor + vol cap + risk asset cap + commodity tiered + return floor degradable)

## Tech Stack

- **Language:** Python 3.14
- **Dependencies:** numpy, scipy, pandas, cvxpy
- **Virtual environment:** `.venv` (created with `python3.14 -m venv .venv`)

## Commands

```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run V1 generator (asset-bounds approach)
python3 mvo_saa.py

# Run V2 generator (volatility-target approach)
python3 mvo_saa_v2.py

# Run V3 generator (enhanced constraints approach)
python3 mvo_saa_v3.py

# Run model evaluation (V1/V2/V3/BlackBox comparison)
python3 mvo_evaluation.py
```

There is no test suite, linter, or formatter configured.

## Project Structure

```
mvo_saa.py                              # V1: asset-bounds approach (631 lines)
mvo_saa_v2.py                           # V2: volatility-target approach
mvo_saa_v3.py                           # V3: enhanced constraints (874 lines)
mvo_evaluation.py                       # Model evaluation module (V1/V2/V3/BlackBox comparison)
requirements.txt                        # numpy, scipy, pandas, cvxpy
mvo_105_weights_saa_int_bounds_plus.csv # V1 generated output (105 rows)
mvo_105_weights_saa_v2.csv              # V2 generated output (105 rows)
mvo_105_weights_saa_v3.csv              # V3 generated output (105 rows)
12_420_cust.csv                         # BlackBox 12 typical client portfolios
docs/
  business_rules.md                     # V1 business logic and constraints reference
  math_explanation.md                   # V1 mathematical foundations
  business_rules_v2.md                  # V2 business logic and constraints reference
  math_explanation_v2.md                # V2 mathematical foundations
  business_rules_v3.md                  # V3 business logic and constraints reference (with λ详解, m_risk, k_risk tuned params)
  math_explanation_v3.md                # V3 mathematical foundations (with m_risk, k_risk tuned params)
report/
  outline.md                            # Evaluation framework and methodology (4-model comparison)
  mvo_evaluation_detailed.csv           # Full comparison output (327 rows: V1+V2+V3+BlackBox)
  mvo_evaluation_typical_clients.csv    # 12 typical client case studies
```

## Architecture

### V1 Pipeline (mvo_saa.py)

1. **Build constraints** — synthesize from 3 dimensions (risk level, life stage, need) using asset-level bounds tables
2. **Continuous MVO** — scipy SLSQP optimizer maximizing `U(w) = w^T·μ - 0.5·λ·w^T·Σ·w` with soft return-floor penalty
3. **Integer bounds** — convert continuous bounds to integer percentages (0–100%)
4. **Integer projection** — largest remainder method + greedy constraint repair (max 50 iterations)
5. **Metrics** — expected return, annual volatility, Sharpe ratio

Key design choices:
- Return floor is a **soft constraint** (penalty-based), asset bounds are **hard** (repair-based)
- Fallback strategy: if integer projection fails, reduce equity_min then commodity_min
- All constants hardcoded (no external config files or CLI args)

### V2 Pipeline (mvo_saa_v2.py)

1. **Continuous MVO** — scipy SLSQP optimizer maximizing `U(w) = w^T·μ - 0.5·λ·w^T·Σ·w` with **dual soft penalties** (return floor + volatility target range)
2. **Integer bounds** — derived from continuous solution (center ± bandwidth per risk level), then normalized for feasibility
3. **Integer projection** — same as V1 (largest remainder + greedy repair)
4. **Metrics** — same as V1

Key design choices:
- Both return floor and volatility target are **soft constraints** (penalty-based)
- Life-stage control is at **portfolio level** (volatility range), not asset level
- Integer bounds are **solution-driven** (wrapped around continuous optimum)
- Fallback chain: commodity_min → 0, then alpha_v → 80, then mark infeasible

### V3 Pipeline (mvo_saa_v3.py)

1. **Continuous MVO** — cvxpy solver maximizing `U(w) = w^T·μ - 0.5·λ·w^T·Σ·w` with multi-layer hard constraints
2. **Degradation logic** — return floor cascade (0.07→0.06→0.05→None for 增值), commodity hard→soft→off
3. **Integer bounds** — derived from continuous solution (center ± bandwidth per risk level)
4. **Integer projection** — largest remainder + greedy repair with risk_asset_max enforcement
5. **Metrics** — expected return, volatility, variance, utility, Sharpe ratio

Key design choices:
- **Cash minimum**: hard constraint by life stage (3%–12%)
- **Volatility cap**: sigma_cap = sigma_stage_max × m_risk (hard constraint)
- **Risk asset cap**: risk_asset_max = stage × k_risk × k_need (hard constraint, three-way multiplication)
- **Commodity minimum**: tiered (hard → soft → off based on risk/need eligibility)
- **Return floor**: degradable for 增值/传承, None for 保值
- Solver: cvxpy with OSQP → ECOS → SCS fallback

V3 tuned parameters (optimized for C1/C2 Sharpe ratio ~5% above BlackBox):
- **M_RISK** (volatility multiplier): C1=0.10, C2=0.15, C3=0.80, C4=1.00, C5=1.00
- **K_RISK** (risk asset multiplier): C1=0.15, C2=0.20, C3=0.85, C4=1.00, C5=1.10

## Code Organization

### V1 sections (mvo_saa.py)

1. Constants & inputs (asset params, covariance matrix, lookup tables)
2. `build_constraints()` — constraint synthesis from 3 dimensions
3. `solve_mvo()` — continuous optimization via scipy SLSQP
4. Integer bounds computation (`_safe_ceil`, `_safe_floor`)
5. Integer projection (`largest_remainder`, `project_to_integer`, `check_feasibility`)
6. `compute_metrics()` — return, volatility, Sharpe
7. `main()` — triple nested loop, CSV generation
8. Quality checks — sum validation, bound violations, risk asset cap

### V2 sections (mvo_saa_v2.py)

1. Constants & inputs (shared asset params + V2-specific: sigma_target, global bounds, band_width, alpha_r/alpha_v)
2. `solve_mvo_v2()` — continuous optimization with dual soft penalties (return floor + volatility target)
3. `derive_int_bounds()` — integer bounds from continuous solution (center ± bandwidth)
4. `normalize_bounds()` — ensure bounds admit feasible integer solutions
5. Integer projection (`largest_remainder`, `project_to_integer`, `check_feasibility`)
6. `compute_metrics()` — return, volatility, Sharpe
7. `main()` — triple nested loop with fallback chain, CSV generation
8. Quality checks — sum validation, bound violations, risk asset cap

### V3 sections (mvo_saa_v3.py)

1. Constants & inputs (asset params, covariance matrix, constraint tables: CASH_MIN_STAGE, SIGMA_STAGE_MAX, M_RISK, RISK_ASSET_MAX_STAGE, K_RISK, K_NEED_RISKASSET)
2. `ensure_psd()` — PSD correction for covariance matrix
3. `solve_mvo_v3_core()` — continuous optimization with multi-layer constraints via cvxpy
4. `solve_mvo_v3_with_degradation()` — wrapper with floor/commodity degradation logic
5. Integer projection (`largest_remainder`, `derive_int_bounds`, `normalize_bounds`, `project_to_integer`, `repair_integer_weights`)
6. `compute_metrics()` — return, volatility, variance, utility, Sharpe
7. `main()` — triple nested loop with degradation tracking, CSV generation
8. Quality checks — 7 compliance checks + degradation summary

## Coding Conventions

- `UPPER_CASE` for constants, `snake_case` for functions and variables
- No type hints
- Section headers marked with `# ===` dividers
- No PEP 8 enforcement
- Procedural style with numpy vectorized operations
- V1, V2, and V3 are fully independent files (no shared modules)
