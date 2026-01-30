#!/usr/bin/env python3
"""
MVO 105 SAA Integer Weights Generator - V3 Optimized
(Cash Floor + Volatility Cap + Risk Asset Cap + Commodity Tiered + Return Floor Degradable)

Generate 105 SAA configurations (5 risk x 7 life stages x 3 needs)
with classic MVO utility objective and enhanced constraints.
Integer percentage weights (0-100).
"""

import math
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
LAMBDA_MAP = {"C1": 10.0, "C2": 6.5, "C3": 4.2, "C4": 2.7, "C5": 1.8}

# Life stage -> cash minimum (hard constraint)
CASH_MIN_STAGE = {
    "刚毕业": 0.03,
    "单身青年": 0.04,
    "二人世界": 0.07,
    "小孩学前": 0.10,
    "小孩成年前": 0.08,
    "子女成年": 0.06,
    "退休": 0.12,
}

# Life stage -> sigma_stage_max (base volatility cap before risk adjustment)
SIGMA_STAGE_MAX = {
    "刚毕业": 0.16,
    "单身青年": 0.15,
    "二人世界": 0.14,
    "小孩学前": 0.14,
    "小孩成年前": 0.14,
    "子女成年": 0.12,
    "退休": 0.10,
}

# Risk level -> multiplier for sigma_cap
# C1 most conservative (lowest multiplier), C5 most aggressive (highest multiplier)
# Adjusted: C1->0.10, C2->0.15 to beat BlackBox Sharpe by ~5%
M_RISK = {"C1": 0.10, "C2": 0.15, "C3": 0.80, "C4": 1.00, "C5": 1.00}

# Life stage -> risk asset max (equity + commodity base cap)
RISK_ASSET_MAX_STAGE = {
    "刚毕业": 0.85,
    "单身青年": 0.80,
    "二人世界": 0.75,
    "小孩学前": 0.65,
    "小孩成年前": 0.55,
    "子女成年": 0.45,
    "退休": 0.30,
}

# Risk level -> multiplier for risk asset cap
# Adjusted: C1->0.15, C2->0.20 to beat BlackBox Sharpe by ~5%
K_RISK = {"C1": 0.15, "C2": 0.20, "C3": 0.85, "C4": 1.00, "C5": 1.10}

# Need -> multiplier for risk asset cap
K_NEED_RISKASSET = {"保值": 0.75, "增值": 1.00, "传承": 0.90}

# Commodity minimum settings
COMMODITY_MIN_HARD = 0.05
BETA_CMD = 0.02  # Soft penalty coefficient for commodity slack

# Return floor degradation by need
# For each need, try floor candidates in order until feasible
RETURN_FLOOR_CANDIDATES = {
    "保值": [None],                          # No floor
    "传承": [0.05, None],                    # Try 0.05, then remove
    "增值": [0.07, 0.06, 0.05, None],        # Degrade: 0.07 -> 0.06 -> 0.05 -> None
}

# Integer bounds bandwidth by risk level (percentage points)
BAND_WIDTH = {"C1": 4, "C2": 6, "C3": 8, "C4": 10, "C5": 12}

# Solver preference order
SOLVER_ORDER = [cp.OSQP, cp.ECOS, cp.SCS]


# =============================================================================
# Section 2: PSD Correction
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

    # Clip negative eigenvalues to epsilon (default 0)
    eigenvalues_corrected = np.clip(eigenvalues, epsilon, None)

    # Reconstruct matrix
    sigma_psd = eigenvectors @ np.diag(eigenvalues_corrected) @ eigenvectors.T

    # Ensure symmetry again
    sigma_psd = (sigma_psd + sigma_psd.T) / 2.0

    return sigma_psd


# =============================================================================
# Section 3: cvxpy MVO Solver with Degradation Logic
# =============================================================================

def solve_mvo_v3_core(
    mu,
    sigma,
    lam,
    cash_min,
    risk_asset_max,
    sigma_cap,
    return_floor,
    cmd_rule,
    beta_cmd,
):
    """
    Solve continuous MVO with V3 constraints.

    Optimization problem:
        maximize: U(w) = w^T @ mu - (lambda/2) * (w^T @ Sigma @ w) - beta_cmd * s_cmd

        subject to:
            (1) sum(w) = 1
            (2) w >= 0
            (3) w[CASH] >= cash_min
            (4) w[EQUITY] + w[COMMODITY] <= risk_asset_max
            (5) w^T @ mu >= return_floor  (if return_floor is not None)
            (6) w^T @ Sigma @ w <= sigma_cap^2
            (7a) if cmd_rule == "hard": w[COMMODITY] >= COMMODITY_MIN_HARD
            (7b) if cmd_rule == "soft": w[COMMODITY] + s_cmd >= COMMODITY_MIN_HARD, s_cmd >= 0
            (7c) if cmd_rule == "off": no commodity minimum constraint

    Returns:
        dict with keys: w, s_cmd, status, solver_used
    """
    n = len(mu)

    # Decision variables
    w = cp.Variable(n)

    # Slack variable for commodity (only if soft)
    if cmd_rule == "soft":
        s_cmd = cp.Variable(nonneg=True)
    else:
        s_cmd = None

    # Expressions
    ret = mu @ w
    risk = cp.quad_form(w, sigma)

    # Objective: maximize utility minus slack penalty (if applicable)
    utility = ret - (lam / 2.0) * risk
    if cmd_rule == "soft" and s_cmd is not None:
        objective = cp.Maximize(utility - beta_cmd * s_cmd)
    else:
        objective = cp.Maximize(utility)

    # Constraints
    constraints = [
        cp.sum(w) == 1,                          # (1) Full investment
        w >= 0,                                   # (2) No short selling
        w[0] >= cash_min,                        # (3) Cash minimum
        w[2] + w[3] <= risk_asset_max,           # (4) Risk asset cap
        risk <= sigma_cap ** 2,                  # (6) Volatility cap
    ]

    # (5) Return floor (optional)
    if return_floor is not None:
        constraints.append(ret >= return_floor)

    # (7) Commodity minimum
    if cmd_rule == "hard":
        constraints.append(w[3] >= COMMODITY_MIN_HARD)
    elif cmd_rule == "soft":
        constraints.append(w[3] + s_cmd >= COMMODITY_MIN_HARD)
    # else "off": no constraint

    # Define problem
    problem = cp.Problem(objective, constraints)

    # Result container
    result = {
        "w": None,
        "s_cmd": None,
        "status": "unsolved",
        "solver_used": None,
        "raw_status": None,
    }

    # Try solvers in order
    for solver in SOLVER_ORDER:
        try:
            problem.solve(solver=solver, verbose=False)

            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                w_val = w.value

                # Post-processing: clip tiny negatives, renormalize
                w_val = np.maximum(w_val, 0.0)
                w_sum = np.sum(w_val)
                if w_sum > 0:
                    w_val = w_val / w_sum

                result["w"] = w_val
                result["s_cmd"] = float(s_cmd.value) if s_cmd is not None and s_cmd.value is not None else 0.0
                result["status"] = "optimal" if problem.status == cp.OPTIMAL else "optimal_inaccurate"
                result["solver_used"] = solver.__name__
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


def solve_mvo_v3_with_degradation(mu, sigma, lam, stage, risk, need):
    """
    Solve MVO V3 with full degradation logic.

    Degradation order:
    1. Try each return_floor candidate for the need type
    2. For each floor: try commodity constraint (hard -> soft if eligible, else off)

    Returns comprehensive result dict with all tracking fields.
    """
    # Compute derived parameters
    cash_min = CASH_MIN_STAGE[stage]
    sigma_cap = SIGMA_STAGE_MAX[stage] * M_RISK[risk]
    risk_asset_max = RISK_ASSET_MAX_STAGE[stage] * K_RISK[risk] * K_NEED_RISKASSET[need]

    # Determine commodity rule eligibility
    # Enabled when: risk in {C3, C4, C5} AND need in {增值, 传承}
    cmd_eligible = (risk in ["C3", "C4", "C5"]) and (need in ["增值", "传承"])

    # Get floor candidates for this need
    floor_candidates = RETURN_FLOOR_CANDIDATES[need]

    # Tracking
    best_result = None
    floor_used = None
    cmd_rule_used = "off"
    cmd_slack_used = float('nan')

    for floor_candidate in floor_candidates:
        # Determine commodity constraint modes to try
        if cmd_eligible:
            # Try hard first, then soft
            cmd_modes = ["hard", "soft"]
        else:
            cmd_modes = ["off"]

        for cmd_mode in cmd_modes:
            result = solve_mvo_v3_core(
                mu=mu,
                sigma=sigma,
                lam=lam,
                cash_min=cash_min,
                risk_asset_max=risk_asset_max,
                sigma_cap=sigma_cap,
                return_floor=floor_candidate,
                cmd_rule=cmd_mode,
                beta_cmd=BETA_CMD,
            )

            if result["w"] is not None:
                # Found feasible solution
                floor_used = floor_candidate
                cmd_rule_used = cmd_mode
                if cmd_mode == "soft":
                    cmd_slack_used = result["s_cmd"] if result["s_cmd"] is not None else 0.0
                else:
                    cmd_slack_used = float('nan')
                best_result = result
                break

        if best_result is not None:
            break

    # Compute target_met
    target_met = False
    if best_result is not None and floor_used is not None:
        exp_ret = float(best_result["w"] @ mu)
        target_met = (exp_ret >= floor_used - 1e-6)

    return {
        "result": best_result,
        "floor_used": floor_used,
        "target_met": target_met,
        "cmd_rule": cmd_rule_used,
        "cmd_slack": cmd_slack_used,
        "cash_min": cash_min,
        "sigma_cap": sigma_cap,
        "risk_asset_max": risk_asset_max,
    }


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
            reduce_amt = min(excess, bounds[k])
            bounds[k] -= reduce_amt
            excess -= reduce_amt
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


def project_to_integer(w_cont, int_bounds, risk_asset_max_pct=None):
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

        # Enforce risk asset cap (equity + commodity)
        if risk_asset_max_pct is not None:
            risk_assets = w_int[2] + w_int[3]  # equity + commodity
            if risk_assets > risk_asset_max_pct:
                excess = risk_assets - risk_asset_max_pct
                # Reduce equity first, then commodity
                for i in [2, 3]:  # equity, commodity
                    if excess <= 0:
                        break
                    reduce = min(excess, w_int[i] - mins[i])
                    if reduce > 0:
                        w_int[i] -= reduce
                        excess -= reduce
                        # Give to bond first, then cash
                        for j in [1, 0]:  # bond, cash
                            room = maxs[j] - w_int[j]
                            give = min(reduce, room)
                            w_int[j] += give
                            reduce -= give
                            if reduce <= 0:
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


def repair_integer_weights(w_cont, int_bounds, risk_asset_max_pct=None):
    """
    Fallback repair for integer projection.
    Progressively reduce equity_min_pct then commodity_min_pct.
    Returns (w_int, int_bounds, reason).
    """
    # First try with original bounds
    w_int = project_to_integer(w_cont, int_bounds, risk_asset_max_pct)
    feasible, reason = check_feasibility(w_int, int_bounds)
    if feasible:
        return w_int, int_bounds, ""

    # Fallback: reduce equity_min_pct progressively
    ib2 = dict(int_bounds)
    for eq_min_try in range(int_bounds["equity_min_pct"], -1, -1):
        ib2["equity_min_pct"] = eq_min_try
        w_int2 = project_to_integer(w_cont, ib2, risk_asset_max_pct)
        f2, _ = check_feasibility(w_int2, ib2)
        if f2:
            return w_int2, ib2, f"fallback: equity_min reduced to {eq_min_try}"

    # Fallback: also reduce commodity_min_pct
    ib3 = dict(ib2)
    for com_min_try in range(int_bounds["commodity_min_pct"], -1, -1):
        ib3["commodity_min_pct"] = com_min_try
        w_int3 = project_to_integer(w_cont, ib3, risk_asset_max_pct)
        f3, _ = check_feasibility(w_int3, ib3)
        if f3:
            return w_int3, ib3, f"fallback: equity_min=0, commodity_min reduced to {com_min_try}"

    # Still not feasible
    return w_int, int_bounds, f"int_proj_infeasible: {reason}"


# =============================================================================
# Section 5: Metrics Calculation
# =============================================================================

def compute_metrics(w_final, mu, sigma, rf, lam):
    """
    Compute all output metrics for V3.

    Returns:
        dict with exp_return, ann_vol, ann_var, utility, sharpe_excess_rf, sharpe_note
    """
    w = np.asarray(w_final)

    # Expected return
    exp_return = float(w @ mu)

    # Variance and volatility
    ann_var = float(w @ sigma @ w)
    ann_vol = math.sqrt(max(ann_var, 0.0))

    # Utility
    utility = exp_return - 0.5 * lam * ann_var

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
        "sharpe_excess_rf": sharpe,
        "sharpe_note": sharpe_note,
    }


# =============================================================================
# Section 6: Main Loop + CSV Output
# =============================================================================

def main():
    # Apply PSD correction to covariance matrix
    sigma_psd = ensure_psd(SIGMA_ANN)

    rows = []
    counters = {
        "optimal": 0,
        "infeasible": 0,
        "solver_failed": 0,
        "floor_degraded": 0,
        "cmd_degraded": 0,
    }

    for risk in RISK_LEVELS:
        for stage in LIFE_STAGES:
            for need in NEEDS:
                lam = LAMBDA_MAP[risk]

                # Solve with degradation
                solve_result = solve_mvo_v3_with_degradation(
                    mu=MU_ANN,
                    sigma=sigma_psd,
                    lam=lam,
                    stage=stage,
                    risk=risk,
                    need=need,
                )

                result = solve_result["result"]

                # Handle infeasible or solver_failed case
                if result is None or result["w"] is None:
                    status = result["status"] if result else "solver_failed"
                    if status == "infeasible":
                        counters["infeasible"] += 1
                    else:
                        counters["solver_failed"] += 1

                    row = {
                        "model_version": "V3",
                        "life_stage": stage,
                        "risk_level": risk,
                        "need": need,
                        "lambda": lam,
                        "sigma_cap": round(solve_result["sigma_cap"], 6),
                        "cash_min": round(solve_result["cash_min"], 6),
                        "risk_asset_max": round(solve_result["risk_asset_max"], 6),
                        "cmd_rule": solve_result["cmd_rule"],
                        "cmd_slack": None,
                        "floor_used": solve_result["floor_used"],
                        "target_met": False,
                        "w_cash": None,
                        "w_bond": None,
                        "w_equity": None,
                        "w_commodity": None,
                        "exp_return": None,
                        "ann_vol": None,
                        "ann_var": None,
                        "utility": None,
                        "sharpe_excess_rf": None,
                        "status": status,
                    }
                    rows.append(row)
                    continue

                counters["optimal"] += 1

                # Track degradation statistics
                original_floor = RETURN_FLOOR_CANDIDATES[need][0]
                if solve_result["floor_used"] != original_floor:
                    counters["floor_degraded"] += 1
                if solve_result["cmd_rule"] == "soft":
                    counters["cmd_degraded"] += 1

                # Integer projection with fallback repair
                w_cont = result["w"]
                int_bounds = derive_int_bounds(w_cont, risk)
                # Convert risk_asset_max to integer percentage for projection
                risk_asset_max_pct = int(solve_result["risk_asset_max"] * 100)
                w_int, int_bounds, repair_reason = repair_integer_weights(w_cont, int_bounds, risk_asset_max_pct)

                # Compute metrics on final integer weights
                w_final = w_int.astype(float) / 100.0
                metrics = compute_metrics(w_final, MU_ANN, sigma_psd, RF, lam)

                # Build row
                row = {
                    "model_version": "V3",
                    "life_stage": stage,
                    "risk_level": risk,
                    "need": need,
                    "lambda": lam,
                    "sigma_cap": round(solve_result["sigma_cap"], 6),
                    "cash_min": round(solve_result["cash_min"], 6),
                    "risk_asset_max": round(solve_result["risk_asset_max"], 6),
                    "cmd_rule": solve_result["cmd_rule"],
                    "cmd_slack": round(solve_result["cmd_slack"], 6) if not math.isnan(solve_result["cmd_slack"]) else None,
                    "floor_used": solve_result["floor_used"],
                    "target_met": solve_result["target_met"],
                    "w_cash": int(w_int[0]),
                    "w_bond": int(w_int[1]),
                    "w_equity": int(w_int[2]),
                    "w_commodity": int(w_int[3]),
                    "exp_return": round(metrics["exp_return"], 6),
                    "ann_vol": round(metrics["ann_vol"], 6),
                    "ann_var": round(metrics["ann_var"], 6),
                    "utility": round(metrics["utility"], 6),
                    "sharpe_excess_rf": round(metrics["sharpe_excess_rf"], 6) if not math.isnan(metrics["sharpe_excess_rf"]) else None,
                    "status": result["status"],
                }
                rows.append(row)

    df = pd.DataFrame(rows)

    # ==========================================================================
    # Section 7: Quality Checks
    # ==========================================================================
    print("=" * 70)
    print("QUALITY CHECKS (V3 - Enhanced Constraints)")
    print("=" * 70)

    n_total = len(df)
    print(f"Total rows: {n_total}")
    print(f"Optimal: {counters['optimal']}")
    print(f"Infeasible: {counters['infeasible']}")
    print(f"Solver failed: {counters['solver_failed']}")
    print(f"Floor degraded: {counters['floor_degraded']}")
    print(f"Commodity soft fallback: {counters['cmd_degraded']}")

    # Filter solved rows
    solved = df[df["status"].isin(["optimal", "optimal_inaccurate"])].copy()

    if len(solved) > 0:
        weight_cols = ["w_cash", "w_bond", "w_equity", "w_commodity"]

        # Check 1: Sum = 100
        solved["_sum"] = solved[weight_cols].sum(axis=1)
        bad_sum = solved[solved["_sum"] != 100]
        if len(bad_sum) > 0:
            print(f"\nERROR: {len(bad_sum)} rows have sum != 100:")
            print(bad_sum[["risk_level", "life_stage", "need", "_sum"]].head(10).to_string())
        else:
            print("\nAll solved rows sum to 100: OK")

        # Check 2: Non-negativity
        neg_weights = solved[(solved[weight_cols] < 0).any(axis=1)]
        if len(neg_weights) > 0:
            print(f"ERROR: {len(neg_weights)} rows have negative weights")
        else:
            print("All weights non-negative: OK")

        # Check 3: Cash minimum compliance
        cash_violations = 0
        for _, row in solved.iterrows():
            expected_min_pct = CASH_MIN_STAGE[row["life_stage"]] * 100
            if row["w_cash"] < expected_min_pct - 0.5:  # Allow 0.5% tolerance for rounding
                cash_violations += 1
        if cash_violations > 0:
            print(f"WARNING: {cash_violations} rows violate cash minimum")
        else:
            print("Cash minimum compliance: OK")

        # Check 4: Risk asset cap compliance
        risk_asset_violations = 0
        for _, row in solved.iterrows():
            actual_risk = row["w_equity"] + row["w_commodity"]
            cap_pct = row["risk_asset_max"] * 100
            if actual_risk > cap_pct + 0.5:  # Allow 0.5% tolerance
                risk_asset_violations += 1
        if risk_asset_violations > 0:
            print(f"WARNING: {risk_asset_violations} rows violate risk asset cap")
        else:
            print("Risk asset cap compliance: OK")

        # Check 5: Volatility cap compliance
        vol_violations = 0
        for _, row in solved.iterrows():
            if row["ann_vol"] > row["sigma_cap"] + 0.005:  # 0.5% tolerance
                vol_violations += 1
        if vol_violations > 0:
            print(f"WARNING: {vol_violations} rows violate volatility cap")
        else:
            print("Volatility cap compliance: OK")

        # Check 6: Return floor compliance (where applicable)
        floor_violations = 0
        for _, row in solved.iterrows():
            if row["floor_used"] is not None and pd.notna(row["floor_used"]):
                if row["exp_return"] < row["floor_used"] - 0.005:
                    floor_violations += 1
        if floor_violations > 0:
            print(f"WARNING: {floor_violations} rows violate return floor")
        else:
            print("Return floor compliance: OK")

        # Check 7: Commodity hard minimum (where hard constraint applied)
        cmd_hard_violations = 0
        for _, row in solved.iterrows():
            if row["cmd_rule"] == "hard":
                if row["w_commodity"] < 5 - 0.5:  # Allow 0.5% tolerance
                    cmd_hard_violations += 1
        if cmd_hard_violations > 0:
            print(f"WARNING: {cmd_hard_violations} rows violate commodity hard minimum")
        else:
            print("Commodity hard minimum compliance: OK")

        # Statistics by risk level
        print("\n--- Statistics by Risk Level ---")
        print(f"{'Risk':<6} {'Vol Min':>10} {'Vol Med':>10} {'Vol Max':>10} {'Ret Min':>10} {'Ret Med':>10} {'Ret Max':>10}")
        print("-" * 70)
        for risk in RISK_LEVELS:
            subset = solved[solved["risk_level"] == risk]
            if len(subset) > 0:
                print(f"{risk:<6} {subset['ann_vol'].min():>10.4f} {subset['ann_vol'].median():>10.4f} {subset['ann_vol'].max():>10.4f} "
                      f"{subset['exp_return'].min():>10.4f} {subset['exp_return'].median():>10.4f} {subset['exp_return'].max():>10.4f}")

        # Degradation summary
        print("\n--- Degradation Summary ---")
        cmd_summary = solved["cmd_rule"].value_counts()
        print(f"Commodity rule distribution: {cmd_summary.to_dict()}")

        floor_none = solved[solved["floor_used"].isna()].shape[0]
        print(f"Rows with no return floor: {floor_none}")

        # Floor usage breakdown
        print("\n--- Floor Usage by Need ---")
        for need_val in NEEDS:
            subset = solved[solved["need"] == need_val]
            if len(subset) > 0:
                floor_counts = subset["floor_used"].value_counts(dropna=False)
                print(f"{need_val}: {floor_counts.to_dict()}")

        # Drop helper column
        solved.drop(columns=["_sum"], inplace=True)

    # Show infeasible rows
    infeasible_rows = df[df["status"] == "infeasible"]
    if len(infeasible_rows) > 0:
        print(f"\nINFEASIBLE ROWS ({len(infeasible_rows)}):")
        cols_show = ["risk_level", "life_stage", "need", "sigma_cap", "risk_asset_max", "cash_min"]
        print(infeasible_rows[cols_show].to_string())

    # Output CSV
    output_path = "mvo_105_weights_saa_v3.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nOutput file: {output_path}")
    print(f"Shape: {df.shape}")
    print("=" * 70)


if __name__ == "__main__":
    main()
