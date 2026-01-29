#!/usr/bin/env python3
"""
MVO 105 SAA Integer Weights Generator - V4 (Soft Volatility Constraint with Slack)
Generate 105 SAA configurations (5 risk x 7 life stages x 3 needs)
with classic MVO utility objective, hard volatility cap, and soft volatility target
via slack variable penalized in the objective.
Integer percentage weights (0-100).
"""

import math
import os
import numpy as np
import pandas as pd
import cvxpy as cp

# =============================================================================
# Section 1: Constants & Inputs
# =============================================================================

ASSETS = ["CASH", "BOND", "EQUITY", "COMMODITY"]

# Expected annual returns (order: CASH, BOND, EQUITY, COMMODITY)
MU_ANN = np.array([0.0244, 0.0400, 0.1302, 0.0779])

# Annualized covariance matrix (already in CASH, BOND, EQUITY, COMMODITY order)
SIGMA_ANN = np.array([
    [0.000010, 0.000003, 0.000091, -0.000085],
    [0.000003, 0.000422, -0.000985, -0.000024],
    [0.000091, -0.000985, 0.068279, -0.000274],
    [-0.000085, -0.000024, -0.000274, 0.009452],
], dtype=float)

RF = 0.014

# 105 combos: 5 risk x 7 stages x 3 needs
RISK_LEVELS = ["C1", "C2", "C3", "C4", "C5"]
LIFE_STAGES = ["刚毕业", "单身青年", "二人世界", "小孩学前", "小孩成年前", "子女成年", "退休"]
NEEDS = ["保值", "增值", "传承"]

# Risk level -> lambda (risk aversion coefficient)
# C1 most conservative (highest lambda), C5 most aggressive (lowest lambda)
LAMBDA_MAP = {"C1": 10.0, "C2": 7.0, "C3": 5.0, "C4": 3.0, "C5": 2.0}

# Need -> return floor (hard constraint)
RETURN_FLOOR = {"保值": 0.03, "增值": 0.07, "传承": 0.05}

# Life stage -> sigma_stage_max (base volatility cap before risk adjustment)
SIGMA_STAGE_MAX = {
    "刚毕业": 0.18,
    "单身青年": 0.16,
    "二人世界": 0.14,
    "小孩学前": 0.13,
    "小孩成年前": 0.11,
    "子女成年": 0.10,
    "退休": 0.06,
}

# Risk level -> multiplier for sigma_cap
# C1 most conservative (lowest multiplier), C5 most aggressive (highest multiplier)
M_RISK = {"C1": 0.55, "C2": 0.70, "C3": 0.85, "C4": 0.95, "C5": 1.00}

# Integer bounds bandwidth by risk level (percentage points)
BAND_WIDTH = {"C1": 4, "C2": 6, "C3": 8, "C4": 10, "C5": 12}

# V4-specific: Soft volatility target factor and slack penalty
SOFT_FACTOR = 0.90  # sigma_soft = SOFT_FACTOR * sigma_cap
ALPHA = 50.0        # Slack penalty strength

# Solver preference order (ECOS first for SOC-friendly)
SOLVER_ORDER = [cp.ECOS, cp.SCS]


# =============================================================================
# Section 2: PSD Correction + Cholesky Factor
# =============================================================================

def ensure_psd(sigma, epsilon=0.0):
    """
    Ensure covariance matrix is positive semi-definite.
    Uses eigenvalue decomposition to correct any negative eigenvalues.
    Returns the corrected matrix.
    """
    # Ensure symmetry
    sigma_sym = (sigma + sigma.T) / 2.0

    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_sym)

    # Clip negative eigenvalues to 0
    eigenvalues_corrected = np.clip(eigenvalues, epsilon, None)

    # Reconstruct matrix
    sigma_psd = eigenvectors @ np.diag(eigenvalues_corrected) @ eigenvectors.T

    # Ensure symmetry again
    sigma_psd = (sigma_psd + sigma_psd.T) / 2.0

    return sigma_psd


def compute_cholesky_factor(sigma_psd):
    """
    Compute matrix L such that Sigma = L.T @ L.
    Uses eigenvalue decomposition: L = diag(sqrt(eigvals)) @ eigvecs.T
    This gives ||L @ w||_2 = sqrt(w.T @ Sigma @ w) = portfolio volatility.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_psd)
    # Ensure non-negative eigenvalues
    eigenvalues = np.maximum(eigenvalues, 0.0)
    # L such that Sigma = L.T @ L
    L = np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    return L


# =============================================================================
# Section 3: cvxpy V4 Solver (with slack variable)
# =============================================================================

def solve_mvo_v4(mu, sigma_psd, L, lam, return_floor, sigma_cap, sigma_soft, alpha):
    """
    Solve continuous MVO with soft volatility constraint via slack variable:

    maximize: w^T * mu - (lambda/2) * w^T * Sigma * w - alpha * t^2

    subject to:
        sum(w) = 1
        w >= 0
        w^T * mu >= return_floor
        ||L @ w||_2 <= sigma_cap      (hard volatility cap)
        ||L @ w||_2 <= sigma_soft + t  (soft target, excess absorbed by t)
        t >= 0

    Returns:
        dict with keys: w, t_slack, status, solver_used, objective_value
        w is None if infeasible
    """
    n = len(mu)

    # Decision variables
    w = cp.Variable(n)
    t = cp.Variable(nonneg=True)  # Slack variable for soft constraint

    # Expressions
    exp_return = mu @ w
    var_expr = cp.quad_form(w, sigma_psd)
    vol_expr = cp.norm(L @ w, 2)  # SOC form for volatility

    # Objective: maximize utility minus slack penalty
    # utility = exp_return - (lam/2) * var_expr
    # objective = utility - alpha * t^2
    objective = cp.Maximize(exp_return - (lam / 2.0) * var_expr - alpha * cp.square(t))

    # Constraints
    constraints = [
        cp.sum(w) == 1,              # Full investment
        w >= 0,                       # No short selling
        exp_return >= return_floor,   # Return floor (hard)
        vol_expr <= sigma_cap,        # Hard volatility cap
        vol_expr <= sigma_soft + t,   # Soft target (excess via t)
    ]

    # Define problem
    problem = cp.Problem(objective, constraints)

    # Result container
    result = {
        "w": None,
        "t_slack": None,
        "status": "unsolved",
        "solver_used": None,
        "objective_value": None,
        "raw_status": None,
    }

    # Try solvers in order
    for solver in SOLVER_ORDER:
        try:
            problem.solve(solver=solver, verbose=False)

            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                w_val = w.value
                t_val = t.value

                # Post-processing: clip tiny negatives, renormalize
                w_val = np.maximum(w_val, 0.0)
                w_sum = np.sum(w_val)
                if w_sum > 0:
                    w_val = w_val / w_sum

                # Ensure t is non-negative
                t_val = max(0.0, float(t_val)) if t_val is not None else 0.0

                result["w"] = w_val
                result["t_slack"] = t_val
                result["status"] = "optimal" if problem.status == cp.OPTIMAL else "optimal_inaccurate"
                result["solver_used"] = solver.__name__
                result["objective_value"] = problem.value
                result["raw_status"] = problem.status
                return result

            elif problem.status == cp.INFEASIBLE:
                result["status"] = "infeasible"
                result["solver_used"] = solver.__name__
                result["raw_status"] = problem.status
                # Try next solver to confirm
                continue

        except Exception:
            # Solver failed, try next
            continue

    # All solvers failed or infeasible confirmed
    if result["status"] == "unsolved":
        result["status"] = "solver_failed"

    return result


# =============================================================================
# Section 4: Integer Projection
# =============================================================================

def largest_remainder(w_cont_pct, total=100):
    """Largest Remainder method to round to integers summing to total."""
    floors = np.floor(w_cont_pct).astype(int)
    remainders = w_cont_pct - floors
    deficit = total - floors.sum()

    indices = np.argsort(-remainders)
    for i in range(int(deficit)):
        floors[indices[i]] += 1

    return floors


def derive_int_bounds(w_cont, risk):
    """Derive 8 integer percentage bounds from the continuous solution."""
    band = BAND_WIDTH[risk]

    mins = []
    maxs = []
    for i in range(4):
        center = round(w_cont[i] * 100)
        lo = max(0, center - band)
        hi = min(100, center + band)
        mins.append(lo)
        maxs.append(hi)

    # Ensure min <= max for each asset
    for i in range(4):
        if mins[i] > maxs[i]:
            mins[i] = maxs[i]

    bounds = {
        "cash_min_pct": mins[0],
        "cash_max_pct": maxs[0],
        "bond_min_pct": mins[1],
        "bond_max_pct": maxs[1],
        "equity_min_pct": mins[2],
        "equity_max_pct": maxs[2],
        "commodity_min_pct": mins[3],
        "commodity_max_pct": maxs[3],
    }

    return normalize_bounds(bounds)


def normalize_bounds(bounds):
    """Ensure integer bounds admit at least one feasible solution (sum=100)."""
    keys_min = ["cash_min_pct", "bond_min_pct", "equity_min_pct", "commodity_min_pct"]
    keys_max = ["cash_max_pct", "bond_max_pct", "equity_max_pct", "commodity_max_pct"]

    # Fix 1: sum of mins > 100 -> reduce in order: commodity, equity, bond, cash
    reduce_order = [3, 2, 1, 0]  # commodity first
    sum_min = sum(bounds[k] for k in keys_min)
    if sum_min > 100:
        excess = sum_min - 100
        for idx in reduce_order:
            k = keys_min[idx]
            reduce = min(excess, bounds[k])
            bounds[k] -= reduce
            excess -= reduce
            if excess <= 0:
                break

    # Fix 2: sum of maxs < 100 -> increase in order: bond, cash, equity, commodity
    increase_order = [1, 0, 2, 3]  # bond first
    sum_max = sum(bounds[k] for k in keys_max)
    if sum_max < 100:
        deficit = 100 - sum_max
        for idx in increase_order:
            k = keys_max[idx]
            room = 100 - bounds[k]
            add = min(deficit, room)
            bounds[k] += add
            deficit -= add
            if deficit <= 0:
                break

    # Fix 3: ensure min <= max for each asset
    for i in range(4):
        if bounds[keys_min[i]] > bounds[keys_max[i]]:
            bounds[keys_min[i]] = bounds[keys_max[i]]

    return bounds


def project_to_integer(w_cont, int_bounds):
    """Project continuous weights to integer feasible set (sum=100)."""
    w_pct = w_cont * 100.0
    w_int = largest_remainder(w_pct, total=100)

    mins = np.array([
        int_bounds["cash_min_pct"],
        int_bounds["bond_min_pct"],
        int_bounds["equity_min_pct"],
        int_bounds["commodity_min_pct"],
    ])
    maxs = np.array([
        int_bounds["cash_max_pct"],
        int_bounds["bond_max_pct"],
        int_bounds["equity_max_pct"],
        int_bounds["commodity_max_pct"],
    ])

    # Greedy constraint repair (up to 50 iterations)
    for _ in range(50):
        changed = False

        # Enforce minimums
        for i in range(4):
            if w_int[i] < mins[i]:
                deficit = mins[i] - w_int[i]
                w_int[i] = mins[i]
                donors = [(w_int[j] - mins[j], j) for j in range(4) if j != i and w_int[j] > mins[j]]
                donors.sort(reverse=True)
                for _, j in donors:
                    take = min(deficit, w_int[j] - mins[j])
                    w_int[j] -= take
                    deficit -= take
                    if deficit <= 0:
                        break
                changed = True

        # Enforce maximums
        for i in range(4):
            if w_int[i] > maxs[i]:
                excess = w_int[i] - maxs[i]
                w_int[i] = maxs[i]
                receivers = [(maxs[j] - w_int[j], j) for j in range(4) if j != i and w_int[j] < maxs[j]]
                receivers.sort(reverse=True)
                for _, j in receivers:
                    give = min(excess, maxs[j] - w_int[j])
                    w_int[j] += give
                    excess -= give
                    if excess <= 0:
                        break
                changed = True

        # Ensure sum = 100
        diff = 100 - w_int.sum()
        if diff != 0:
            if diff > 0:
                rooms = [(maxs[i] - w_int[i], i) for i in range(4)]
                rooms.sort(reverse=True)
                for _, i in rooms:
                    add = min(diff, maxs[i] - w_int[i])
                    w_int[i] += add
                    diff -= add
                    if diff <= 0:
                        break
            else:
                excess_list = [(w_int[i] - mins[i], i) for i in range(4)]
                excess_list.sort(reverse=True)
                for _, i in excess_list:
                    remove = min(-diff, w_int[i] - mins[i])
                    w_int[i] -= remove
                    diff += remove
                    if diff >= 0:
                        break
            changed = True

        if not changed:
            break

    return w_int


def check_feasibility(w_int, int_bounds):
    """Check if integer weights are feasible. Returns (feasible, reason)."""
    mins = [
        int_bounds["cash_min_pct"],
        int_bounds["bond_min_pct"],
        int_bounds["equity_min_pct"],
        int_bounds["commodity_min_pct"],
    ]
    maxs = [
        int_bounds["cash_max_pct"],
        int_bounds["bond_max_pct"],
        int_bounds["equity_max_pct"],
        int_bounds["commodity_max_pct"],
    ]
    names = ASSETS

    reasons = []

    if w_int.sum() != 100:
        reasons.append(f"sum={w_int.sum()}!=100")

    for i in range(4):
        if w_int[i] < mins[i]:
            reasons.append(f"{names[i]}={w_int[i]}<min={mins[i]}")
        if w_int[i] > maxs[i]:
            reasons.append(f"{names[i]}={w_int[i]}>max={maxs[i]}")

    if reasons:
        return False, "; ".join(reasons)
    return True, ""


# =============================================================================
# Section 5: Metrics Calculation
# =============================================================================

def compute_metrics(w_final, mu, sigma, rf, lam, alpha, t_slack):
    """
    Compute all output metrics for V4.

    Returns:
        dict with exp_return, ann_vol, ann_var, utility, objective_value, sharpe_excess_rf, sharpe_note
    """
    w = np.asarray(w_final)

    # Expected return
    exp_return = float(w @ mu)

    # Variance and volatility
    ann_var = float(w @ sigma @ w)
    ann_vol = math.sqrt(max(ann_var, 0.0))

    # Utility (without slack penalty)
    utility = exp_return - 0.5 * lam * ann_var

    # Objective value (with slack penalty)
    objective_value = utility - alpha * (t_slack ** 2)

    # Sharpe ratio
    if ann_vol < 1e-8:
        sharpe = float('nan')
        sharpe_note = "ann_vol_too_small"
    else:
        sharpe = (exp_return - rf) / ann_vol
        sharpe_note = ""

    return {
        "exp_return": exp_return,
        "ann_vol": ann_vol,
        "ann_var": ann_var,
        "utility": utility,
        "objective_value": objective_value,
        "sharpe_excess_rf": sharpe,
        "sharpe_note": sharpe_note,
    }


# =============================================================================
# Section 6: Main Loop + CSV Output
# =============================================================================

def main():
    # Apply PSD correction to covariance matrix
    sigma_psd = ensure_psd(SIGMA_ANN)

    # Compute Cholesky factor for SOC constraint
    L = compute_cholesky_factor(sigma_psd)

    rows = []
    n_optimal = 0
    n_infeasible = 0
    n_other = 0

    for risk in RISK_LEVELS:
        for stage in LIFE_STAGES:
            for need in NEEDS:
                # Extract parameters
                lam = LAMBDA_MAP[risk]
                ret_floor = RETURN_FLOOR[need]
                sigma_stage = SIGMA_STAGE_MAX[stage]
                m = M_RISK[risk]
                sigma_cap = sigma_stage * m
                sigma_soft = SOFT_FACTOR * sigma_cap

                # Solve continuous MVO with slack
                result = solve_mvo_v4(
                    mu=MU_ANN,
                    sigma_psd=sigma_psd,
                    L=L,
                    lam=lam,
                    return_floor=ret_floor,
                    sigma_cap=sigma_cap,
                    sigma_soft=sigma_soft,
                    alpha=ALPHA,
                )

                # Handle infeasible or failed cases
                if result["w"] is None:
                    n_infeasible += 1 if result["status"] == "infeasible" else 0
                    n_other += 1 if result["status"] != "infeasible" else 0

                    row = {
                        "model_version": "V4",
                        "life_stage": stage,
                        "risk_level": risk,
                        "need": need,
                        "lambda": lam,
                        "return_floor": ret_floor,
                        "sigma_cap": round(sigma_cap, 6),
                        "sigma_soft": round(sigma_soft, 6),
                        "alpha": ALPHA,
                        "t_slack": None,
                        "w_cash_pct": None,
                        "w_bond_pct": None,
                        "w_equity_pct": None,
                        "w_commodity_pct": None,
                        "exp_return": None,
                        "ann_vol": None,
                        "utility": None,
                        "objective_value": None,
                        "sharpe_excess_rf": None,
                        "status": result["status"],
                        "warning": f"solver status: {result['status']}",
                    }
                    rows.append(row)
                    continue

                n_optimal += 1

                # Derive integer bounds and project
                w_cont = result["w"]
                t_slack_cont = result["t_slack"]
                int_bounds = derive_int_bounds(w_cont, risk)
                w_int = project_to_integer(w_cont, int_bounds)

                # Check integer feasibility
                feasible, reason = check_feasibility(w_int, int_bounds)

                # Fallback repair for integer projection if needed
                if not feasible:
                    # Fallback: reduce equity_min_pct progressively
                    ib2 = dict(int_bounds)
                    for eq_min_try in range(int_bounds["equity_min_pct"], -1, -1):
                        ib2["equity_min_pct"] = eq_min_try
                        w_int2 = project_to_integer(w_cont, ib2)
                        f2, r2 = check_feasibility(w_int2, ib2)
                        if f2:
                            w_int = w_int2
                            int_bounds = ib2
                            feasible = True
                            reason = f"fallback: equity_min reduced to {eq_min_try}"
                            break

                    # Fallback: also reduce commodity_min_pct
                    if not feasible:
                        ib3 = dict(ib2)
                        for com_min_try in range(int_bounds["commodity_min_pct"], -1, -1):
                            ib3["commodity_min_pct"] = com_min_try
                            w_int3 = project_to_integer(w_cont, ib3)
                            f3, r3 = check_feasibility(w_int3, ib3)
                            if f3:
                                w_int = w_int3
                                int_bounds = ib3
                                feasible = True
                                reason = f"fallback: equity_min=0, commodity_min reduced to {com_min_try}"
                                break

                    if not feasible:
                        reason = f"int_proj_infeasible: {reason}"

                # Compute metrics on final integer weights
                w_final = w_int.astype(float) / 100.0
                metrics = compute_metrics(w_final, MU_ANN, sigma_psd, RF, lam, ALPHA, t_slack_cont)

                # Validation warnings
                warnings = []
                if abs(w_int.sum() - 100) > 0:
                    warnings.append(f"sum(w)={w_int.sum()}!=100")
                if np.min(w_int) < 0:
                    warnings.append(f"min(w)={np.min(w_int)}<0")
                warning_str = "; ".join(warnings) if warnings else ""
                if reason and not warning_str:
                    warning_str = reason
                elif reason:
                    warning_str = f"{warning_str}; {reason}"

                # Build row
                row = {
                    "model_version": "V4",
                    "life_stage": stage,
                    "risk_level": risk,
                    "need": need,
                    "lambda": lam,
                    "return_floor": ret_floor,
                    "sigma_cap": round(sigma_cap, 6),
                    "sigma_soft": round(sigma_soft, 6),
                    "alpha": ALPHA,
                    "t_slack": round(t_slack_cont, 6),
                    "w_cash_pct": int(w_int[0]),
                    "w_bond_pct": int(w_int[1]),
                    "w_equity_pct": int(w_int[2]),
                    "w_commodity_pct": int(w_int[3]),
                    "exp_return": round(metrics["exp_return"], 6),
                    "ann_vol": round(metrics["ann_vol"], 6),
                    "utility": round(metrics["utility"], 6),
                    "objective_value": round(metrics["objective_value"], 6),
                    "sharpe_excess_rf": round(metrics["sharpe_excess_rf"], 6) if not math.isnan(metrics["sharpe_excess_rf"]) else None,
                    "status": result["status"],
                    "warning": warning_str,
                }
                rows.append(row)

    df = pd.DataFrame(rows)

    # ==========================================================================
    # Section 7: Quality Checks
    # ==========================================================================
    print("=" * 70)
    print("QUALITY CHECKS (V4 - Soft Volatility Constraint with Slack)")
    print("=" * 70)

    n_total = len(df)
    print(f"Total rows: {n_total}")
    print(f"Optimal: {n_optimal}")
    print(f"Infeasible: {n_infeasible}")
    print(f"Other failures: {n_other}")

    # Filter solved rows
    solved = df[df["status"].isin(["optimal", "optimal_inaccurate"])].copy()

    if len(solved) > 0:
        # Check sum = 100
        weight_cols = ["w_cash_pct", "w_bond_pct", "w_equity_pct", "w_commodity_pct"]
        solved["_sum"] = solved[weight_cols].sum(axis=1)
        bad_sum = solved[solved["_sum"] != 100]
        if len(bad_sum) > 0:
            print(f"\nERROR: {len(bad_sum)} rows have sum != 100:")
            print(bad_sum[["risk_level", "life_stage", "need", "_sum"]].head(10).to_string())
        else:
            print("\nAll solved rows sum to 100: OK")

        # Check non-negativity
        neg_weights = solved[(solved[weight_cols] < 0).any(axis=1)]
        if len(neg_weights) > 0:
            print(f"ERROR: {len(neg_weights)} rows have negative weights")
        else:
            print("All weights non-negative: OK")

        # Check return floor compliance (with tolerance for integer rounding)
        ret_violations = 0
        for _, row in solved.iterrows():
            if row["exp_return"] < row["return_floor"] - 0.005:
                ret_violations += 1
        if ret_violations > 0:
            print(f"WARNING: {ret_violations} rows may violate return floor (>0.5% below)")
        else:
            print("Return floor compliance (with 0.5% tolerance): OK")

        # Check hard volatility cap compliance
        vol_violations = 0
        for _, row in solved.iterrows():
            if row["ann_vol"] > row["sigma_cap"] + 0.005:
                vol_violations += 1
        if vol_violations > 0:
            print(f"WARNING: {vol_violations} rows may violate hard volatility cap (>0.5% above)")
        else:
            print("Hard volatility cap compliance (with 0.5% tolerance): OK")

        # Slack usage statistics
        print("\n--- Slack Variable Statistics ---")
        t_slack_col = solved["t_slack"]
        print(f"Min t_slack: {t_slack_col.min():.6f}")
        print(f"Max t_slack: {t_slack_col.max():.6f}")
        print(f"Mean t_slack: {t_slack_col.mean():.6f}")
        print(f"Rows with t_slack > 0: {(t_slack_col > 1e-6).sum()}")

        # Check soft target behavior
        soft_exceeded = 0
        for _, row in solved.iterrows():
            if row["ann_vol"] > row["sigma_soft"] + 1e-6:
                soft_exceeded += 1
        print(f"Rows where ann_vol > sigma_soft: {soft_exceeded}")

        # Drop helper column
        solved.drop(columns=["_sum"], inplace=True)

    # Show rows with warnings
    warned = df[df["warning"] != ""]
    if len(warned) > 0:
        print(f"\nRows with warnings ({len(warned)}):")
        cols_show = ["risk_level", "life_stage", "need", "status", "warning"]
        print(warned[cols_show].head(10).to_string())

    # Show infeasible rows
    infeasible_rows = df[df["status"] == "infeasible"]
    if len(infeasible_rows) > 0:
        print(f"\nINFEASIBLE ROWS ({len(infeasible_rows)}):")
        cols_show = ["risk_level", "life_stage", "need", "sigma_cap", "return_floor"]
        print(infeasible_rows[cols_show].to_string())

    # Output CSV
    output_path = "mvo_105_weights_saa_v4.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nOutput file: {output_path}")
    print(f"Shape: {df.shape}")

    # ==========================================================================
    # Section 8: V3 vs V4 Comparison Summary
    # ==========================================================================
    v3_path = "mvo_105_weights_saa_v3.csv"
    if os.path.exists(v3_path):
        print("\n" + "=" * 70)
        print("V3 vs V4 COMPARISON SUMMARY")
        print("=" * 70)

        df_v3 = pd.read_csv(v3_path)
        df_v4 = df

        # Only compare solved rows
        v3_solved = df_v3[df_v3["status"].isin(["optimal", "optimal_inaccurate"])].copy()
        v4_solved = df_v4[df_v4["status"].isin(["optimal", "optimal_inaccurate"])].copy()

        print(f"\nV3 solved rows: {len(v3_solved)}")
        print(f"V4 solved rows: {len(v4_solved)}")

        # Compare by risk level
        print("\n--- Ann Vol Distribution by Risk Level ---")
        print(f"{'Risk':<6} {'V3 min':>10} {'V3 med':>10} {'V3 max':>10} {'V4 min':>10} {'V4 med':>10} {'V4 max':>10}")
        print("-" * 70)
        for risk in RISK_LEVELS:
            v3_r = v3_solved[v3_solved["risk_level"] == risk]["ann_vol"]
            v4_r = v4_solved[v4_solved["risk_level"] == risk]["ann_vol"]
            if len(v3_r) > 0 and len(v4_r) > 0:
                print(f"{risk:<6} {v3_r.min():>10.4f} {v3_r.median():>10.4f} {v3_r.max():>10.4f} "
                      f"{v4_r.min():>10.4f} {v4_r.median():>10.4f} {v4_r.max():>10.4f}")

        print("\n--- Exp Return Distribution by Risk Level ---")
        print(f"{'Risk':<6} {'V3 min':>10} {'V3 med':>10} {'V3 max':>10} {'V4 min':>10} {'V4 med':>10} {'V4 max':>10}")
        print("-" * 70)
        for risk in RISK_LEVELS:
            v3_r = v3_solved[v3_solved["risk_level"] == risk]["exp_return"]
            v4_r = v4_solved[v4_solved["risk_level"] == risk]["exp_return"]
            if len(v3_r) > 0 and len(v4_r) > 0:
                print(f"{risk:<6} {v3_r.min():>10.4f} {v3_r.median():>10.4f} {v3_r.max():>10.4f} "
                      f"{v4_r.min():>10.4f} {v4_r.median():>10.4f} {v4_r.max():>10.4f}")

        # Merge for direct comparison (on common solved rows)
        v3_key = v3_solved[["risk_level", "life_stage", "need", "ann_vol", "exp_return"]].copy()
        v3_key.columns = ["risk_level", "life_stage", "need", "ann_vol_v3", "exp_return_v3"]
        v4_key = v4_solved[["risk_level", "life_stage", "need", "ann_vol", "exp_return"]].copy()
        v4_key.columns = ["risk_level", "life_stage", "need", "ann_vol_v4", "exp_return_v4"]

        merged = pd.merge(v3_key, v4_key, on=["risk_level", "life_stage", "need"], how="inner")
        if len(merged) > 0:
            merged["vol_diff"] = merged["ann_vol_v4"] - merged["ann_vol_v3"]
            merged["ret_diff"] = merged["exp_return_v4"] - merged["exp_return_v3"]

            print(f"\n--- Direct Comparison (matched rows: {len(merged)}) ---")
            print(f"Avg vol diff (V4 - V3): {merged['vol_diff'].mean():.6f}")
            print(f"Avg ret diff (V4 - V3): {merged['ret_diff'].mean():.6f}")
            print(f"Rows where V4 has lower vol: {(merged['vol_diff'] < -1e-6).sum()}")
            print(f"Rows where V4 has same vol: {(abs(merged['vol_diff']) <= 1e-6).sum()}")
            print(f"Rows where V4 has higher vol: {(merged['vol_diff'] > 1e-6).sum()}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
