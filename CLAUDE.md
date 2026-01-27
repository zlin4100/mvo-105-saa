# CLAUDE.md

## Project Overview

MVO-105 SAA Integer Weights Generator — a financial optimization system that generates 105 Strategic Asset Allocation (SAA) configurations using Mean-Variance Optimization (MVO). Produces integer-weight portfolios across 4 asset classes (Cash, Bond, Equity, Commodity) for every combination of 5 risk levels × 7 life stages × 3 financial needs.

## Tech Stack

- **Language:** Python 3.14
- **Dependencies:** numpy, scipy, pandas
- **Virtual environment:** `.venv` (created with `python3.14 -m venv .venv`)

## Commands

```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the generator (outputs CSV + quality checks to stdout)
python3 mvo_saa.py
```

There is no test suite, linter, or formatter configured.

## Project Structure

```
mvo_saa.py                              # Single-file application (631 lines)
requirements.txt                        # numpy, scipy, pandas
mvo_105_weights_saa_int_bounds_plus.csv # Generated output (105 rows × 23 cols)
docs/
  business_rules.md                     # Business logic and constraints reference
  math_explanation.md                   # Mathematical foundations (MVO theory)
```

## Architecture

Pipeline per configuration (105 total):

1. **Build constraints** — synthesize from 3 dimensions (risk level, life stage, need)
2. **Continuous MVO** — scipy SLSQP optimizer maximizing `U(w) = w^T·μ - 0.5·λ·w^T·Σ·w` with soft return-floor penalty
3. **Integer bounds** — convert continuous bounds to integer percentages (0–100%)
4. **Integer projection** — largest remainder method + greedy constraint repair (max 50 iterations)
5. **Metrics** — expected return, annual volatility, Sharpe ratio

Key design choices:
- Return floor is a **soft constraint** (penalty-based), asset bounds are **hard** (repair-based)
- Fallback strategy: if integer projection fails, reduce equity_min then commodity_min
- All constants hardcoded (no external config files or CLI args)

## Code Organization (sections in mvo_saa.py)

1. Constants & inputs (asset params, covariance matrix, lookup tables)
2. `build_constraints()` — constraint synthesis from 3 dimensions
3. `solve_mvo()` — continuous optimization via scipy SLSQP
4. Integer bounds computation (`_safe_ceil`, `_safe_floor`)
5. Integer projection (`largest_remainder`, `project_to_integer`, `check_feasibility`)
6. `compute_metrics()` — return, volatility, Sharpe
7. `main()` — triple nested loop, CSV generation
8. Quality checks — sum validation, bound violations, risk asset cap

## Coding Conventions

- `UPPER_CASE` for constants, `snake_case` for functions and variables
- No type hints
- Section headers marked with `# ===` dividers
- No PEP 8 enforcement
- Procedural style with numpy vectorized operations
