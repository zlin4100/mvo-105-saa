#!/usr/bin/env python3
"""
MVO 105 SAA Integer Weights Generator — V3 (Classic Utility + Penalties)
Generate 105 SAA configurations (5 risk × 7 life stages × 3 needs)
with classic utility function + 3 soft penalties + hard volatility guardrails.

Key V3 changes from V2:
- Lambda now active in objective function (was metadata-only in V2)
- Return floor now active via P_ret penalty (was metadata-only in V2)
- P_vol penalty pulls toward sigma_target (replaces V2's hard vol_min)
- P_div penalty for structural stability (anti-corner-solution)
- sigma_cap = sigma_stage_max × m_risk as hard constraint
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# =============================================================================
# Section 1: Constants & Inputs
# =============================================================================

ASSETS = ["CASH", "BOND", "EQUITY", "COMMODITY"]

# Expected annual returns (order: CASH, BOND, EQUITY, COMMODITY)
# Sources: CASH=SHIBOR 1W, BOND=10Y CGB yield, EQUITY=CSI300 ETF, COMMODITY=composite (gold 70% + industrial 30%)
MU = np.array([0.0244, 0.0400, 0.1302, 0.0779])

# Covariance matrix in original order: BOND, CASH, COMMODITY, EQUITY
SIGMA_OLD = np.array([
    [ 0.000705, -0.000006, -0.000042, -0.000805],
    [-0.000006,  0.000004, -0.000041,  0.000071],
    [-0.000042, -0.000041,  0.008157, -0.000348],
    [-0.000805,  0.000071, -0.000348,  0.068733],
])

# Reorder: old [BOND=0, CASH=1, COMMODITY=2, EQUITY=3]
#       -> new [CASH=0, BOND=1, EQUITY=2, COMMODITY=3]
PERM = [1, 0, 3, 2]
SIGMA = SIGMA_OLD[np.ix_(PERM, PERM)]

RF = 0.014

# 105 combos: 5 risk × 7 stages × 3 needs
RISK_LEVELS = ["C1", "C2", "C3", "C4", "C5"]
LIFE_STAGES = ["刚毕业", "单身青年", "二人世界", "小孩学前", "小孩成年前", "子女成年", "退休"]
NEEDS = ["保值", "增值", "传承"]

# Risk level -> base lambda (NOW ACTIVE in V3, was metadata-only in V2)
LAMBDA_MAP = {"C1": 8.5, "C2": 5.5, "C3": 3.5, "C4": 2.5, "C5": 1.5}

# Need -> return floor (NOW ACTIVE via P_ret in V3, was metadata-only in V2)
NEED_RETURN_FLOOR = {"保值": 0.03, "增值": 0.07, "传承": 0.05}

# Need -> lambda adjustment factor (multiplier on base lambda)
# 保值 (preservation): increase lambda to be more conservative
# 增值 (growth): reduce lambda significantly to push for returns
# 传承 (inheritance): between preservation and growth
NEED_LAMBDA_FACTOR = {"保值": 1.3, "增值": 0.4, "传承": 0.75}

# --- V3-specific constants ---

# Life stage -> portfolio annual volatility target range (vol_max used for sigma_cap)
SIGMA_TARGET = {
    "刚毕业":   {"vol_min": 0.12, "vol_max": 0.18},
    "单身青年": {"vol_min": 0.11, "vol_max": 0.16},
    "二人世界": {"vol_min": 0.10, "vol_max": 0.14},
    "小孩学前": {"vol_min": 0.09, "vol_max": 0.13},
    "小孩成年前": {"vol_min": 0.07, "vol_max": 0.11},
    "子女成年": {"vol_min": 0.06, "vol_max": 0.10},
    "退休":     {"vol_min": 0.03, "vol_max": 0.06},
}

# Stage σ_min (only used for computing sigma_target, NOT a hard constraint)
SIGMA_STAGE_MIN = {
    "刚毕业": 0.12,
    "单身青年": 0.11,
    "二人世界": 0.10,
    "小孩学前": 0.09,
    "小孩成年前": 0.07,
    "子女成年": 0.06,
    "退休": 0.03,
}

# Risk level position coefficient k(C) for sigma_target calculation
# k < 0 pulls target below midpoint (conservative), k > 0 above (aggressive)
K_RISK = {"C1": -0.8, "C2": -0.4, "C3": 0.0, "C4": +0.4, "C5": +0.8}

# RiskLevel 风险倍率 m_risk (用于计算硬约束 sigma_cap)
# sigma_cap = sigma_stage_max × m_risk
M_RISK = {"C1": 0.55, "C2": 0.70, "C3": 0.85, "C4": 0.95, "C5": 1.00}

# Penalty coefficients
# ETA: High value to pull volatility toward target (counteract lambda's variance penalty)
# At σ deviation of 0.10 (10%), penalty = 500 × 0.01 = 5.0 (significant)
ETA = 500.0          # P_vol weight (volatility fit penalty)
GAMMA_NEED = {      # P_ret weight by need (return floor penalty)
    "保值": 200.0,   # Strongest penalty for preservation clients (really punish missing floor)
    "增值": 100.0,   # High penalty for growth clients (must chase returns)
    "传承": 150.0,   # Between preservation and growth
}
DELTA = 0.5         # P_div weight (structural stability penalty, reduced to not dominate)

# Global asset bounds (continuous)
CASH_MIN_BASE = 0.00
CASH_MAX_BASE = 0.80
BOND_MIN_BASE = 0.00
BOND_MAX_BASE = 0.95
EQUITY_MIN_BASE = 0.00
EQUITY_MAX_BASE = 0.95
COMMODITY_MIN_BASE = 0.05
COMMODITY_MAX_BASE = 0.35

# Risk assets (EQUITY + COMMODITY) total upper bound
RISK_ASSETS_MAX_BASE = 0.95

# Integer bounds bandwidth by risk level (percentage points)
BAND_WIDTH = {"C1": 4, "C2": 6, "C3": 8, "C4": 10, "C5": 12}

# Per-life-stage cash minimum floor (integer percentage points)
CASH_MIN_BY_STAGE = {
    '刚毕业':      3,
    '单身青年':    4,
    '二人世界':    7,
    '小孩学前':   10,
    '小孩成年前':  8,
    '子女成年':    6,
    '退休':       12,
}

# Optional risk-level boost to cash minimum (integer percentage points)
CASH_BOOST_BY_RISK = {
    'C1': 2,
    'C2': 1,
    'C3': 0,
    'C4': 0,
    'C5': 0,
}


def get_cash_min(life_stage, risk_level, apply_risk_boost=False):
    """Return cash minimum as a float fraction (e.g., 0.12 for 12%)."""
    base = CASH_MIN_BY_STAGE[life_stage]
    if apply_risk_boost:
        boost = CASH_BOOST_BY_RISK.get(risk_level, 0)
        return (base + boost) / 100.0
    return base / 100.0


# =============================================================================
# Section 2: V3 Helper Functions
# =============================================================================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def compute_sigma_params(stage, risk):
    """Compute sigma_target (soft) and sigma_cap (hard) for a (stage, risk) pair.

    Returns:
        sigma_target: soft target for P_vol penalty
        sigma_cap: hard constraint = sigma_stage_max × m_risk
    """
    sigma_min = SIGMA_STAGE_MIN[stage]
    sigma_max = SIGMA_TARGET[stage]["vol_max"]
    sigma_mid = (sigma_min + sigma_max) / 2.0
    half_range = (sigma_max - sigma_min) / 2.0
    sigma_target = sigma_mid + K_RISK[risk] * half_range
    sigma_cap = sigma_max * M_RISK[risk]
    return sigma_target, sigma_cap


def compute_w_ref(stage):
    """Compute reference weights for P_div (structural stability penalty).

    Simple approach: [cash_min, 1 - cash_min, 0, 0]
    (all non-cash weight goes to BOND as the most stable asset).
    Sum is 1 by construction.
    """
    cash_floor = get_cash_min(stage, "C3", apply_risk_boost=False)
    w_ref = np.array([cash_floor, 1.0 - cash_floor, 0.0, 0.0])
    return w_ref


# =============================================================================
# Section 3: V3 Continuous MVO Solver
# =============================================================================

def solve_mvo_v3(mu, sigma, rf, lam, return_floor, gamma_need,
                 sigma_target, sigma_cap, w_ref,
                 commodity_min=COMMODITY_MIN_BASE, cash_min=CASH_MIN_BASE):
    """Solve V3 continuous MVO: classic utility + 3 soft penalties + hard constraints.

    Objective (minimize):
        L(w) = -(w^T mu - rf) + 0.5 * lam * w^T Sigma w
               + eta * (sigma_p - sigma_target)^2
               + gamma_need * max(0, return_floor - w^T mu)^2
               + delta * sum((w_i - w_ref_i)^2)

    Hard constraints:
        sum(w) = 1
        w_i >= 0 (via bounds)
        sigma_p <= sigma_cap
        w_equity + w_commodity <= 0.95
        Asset bounds: cash in [cash_min, 0.80], bond in [0, 0.95],
                      equity in [0, 0.95], commodity in [comm_min, 0.35]

    Returns: w (numpy array of 4 weights) or None if solver fails.
    """
    n = len(mu)

    def objective(w):
        ret_excess = w @ mu - rf
        risk_quad = w @ sigma @ w
        sigma_p = math.sqrt(max(risk_quad, 1e-20))

        # Classic utility (negated for minimization)
        utility = -ret_excess + 0.5 * lam * risk_quad

        # P_vol: volatility fit penalty (pulls toward sigma_target)
        p_vol = ETA * (sigma_p - sigma_target) ** 2

        # P_ret: return floor penalty (one-sided, only when below floor)
        shortfall = max(0.0, return_floor - (w @ mu))
        p_ret = gamma_need * shortfall ** 2

        # P_div: structural stability penalty (anti-corner-solution)
        p_div = DELTA * np.sum((w - w_ref) ** 2)

        return utility + p_vol + p_ret + p_div

    # Bounds per asset
    bounds = [
        (cash_min, CASH_MAX_BASE),           # CASH
        (BOND_MIN_BASE, BOND_MAX_BASE),      # BOND
        (EQUITY_MIN_BASE, EQUITY_MAX_BASE),  # EQUITY
        (commodity_min, COMMODITY_MAX_BASE), # COMMODITY
    ]

    # Hard constraints
    rac = RISK_ASSETS_MAX_BASE
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        # Risk assets cap: equity + commodity <= 0.95
        {"type": "ineq", "fun": lambda w: rac - w[2] - w[3]},
        # sigma_p <= sigma_cap (hard guardrail)
        {"type": "ineq", "fun": lambda w: sigma_cap - math.sqrt(max(w @ sigma @ w, 1e-20))},
    ]
    # NOTE: No sigma_min constraint in V3. P_vol penalty replaces it.

    # Initial guess: equal weight, clipped to bounds
    x0 = np.array([0.25, 0.25, 0.25, 0.25])
    for i in range(n):
        x0[i] = clamp(x0[i], bounds[i][0], bounds[i][1])
    x0 = x0 / x0.sum()

    result = minimize(
        objective, x0, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )

    if not result.success:
        return None

    w = result.x
    w = np.maximum(w, 0.0)
    w = w / w.sum()
    return w


# =============================================================================
# Section 4: Integer Bounds from Continuous Solution
# =============================================================================

def derive_int_bounds(w_cont, risk, commodity_min_used=COMMODITY_MIN_BASE, cash_min_used=CASH_MIN_BASE):
    """Derive 8 integer percentage bounds from the continuous solution."""
    band = BAND_WIDTH[risk]
    commodity_min_pct_floor = round(commodity_min_used * 100)
    cash_min_pct_floor = round(cash_min_used * 100)

    mins = []
    maxs = []
    for i in range(4):
        center = round(w_cont[i] * 100)
        lo = max(0, center - band)
        hi = min(100, center + band)
        mins.append(lo)
        maxs.append(hi)

    # Apply hard caps
    # COMMODITY (index 3)
    maxs[3] = min(maxs[3], round(COMMODITY_MAX_BASE * 100))   # <= 35
    mins[3] = max(mins[3], commodity_min_pct_floor)             # >= 5 (or 0 if fallback)

    # CASH (index 0)
    maxs[0] = min(maxs[0], round(CASH_MAX_BASE * 100))         # <= 80
    mins[0] = max(mins[0], cash_min_pct_floor)                  # >= life-stage cash floor

    # BOND (index 1)
    maxs[1] = min(maxs[1], round(BOND_MAX_BASE * 100))         # <= 95

    # EQUITY (index 2)
    maxs[2] = min(maxs[2], round(EQUITY_MAX_BASE * 100))       # <= 95

    # Risk assets cap: EQUITY_max + COMMODITY_max capped
    risk_assets_max_pct = math.floor(RISK_ASSETS_MAX_BASE * 100)
    if maxs[2] + maxs[3] > risk_assets_max_pct:
        # Reduce equity max first
        maxs[2] = min(maxs[2], risk_assets_max_pct - mins[3])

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
        "risk_assets_max": risk_assets_max_pct,
    }

    return normalize_bounds(bounds, cash_min_floor=cash_min_pct_floor)


# =============================================================================
# Section 5: Bounds Normalization
# =============================================================================

def normalize_bounds(bounds, cash_min_floor=0):
    """Ensure integer bounds admit at least one feasible solution (sum=100)."""
    keys_min = ["cash_min_pct", "bond_min_pct", "equity_min_pct", "commodity_min_pct"]
    keys_max = ["cash_max_pct", "bond_max_pct", "equity_max_pct", "commodity_max_pct"]

    hard_max_caps = [
        round(CASH_MAX_BASE * 100),
        round(BOND_MAX_BASE * 100),
        round(EQUITY_MAX_BASE * 100),
        round(COMMODITY_MAX_BASE * 100),
    ]

    # Fix 1: sum of mins > 100 -> reduce in order: commodity, equity, bond, cash
    reduce_order = [3, 2, 1, 0]  # commodity first
    sum_min = sum(bounds[k] for k in keys_min)
    if sum_min > 100:
        excess = sum_min - 100
        for idx in reduce_order:
            k = keys_min[idx]
            floor = cash_min_floor if idx == 0 else 0
            reduce = min(excess, bounds[k] - floor)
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
            room = hard_max_caps[idx] - bounds[k]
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


# =============================================================================
# Section 6: Integer Weight Projection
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
    risk_max = int_bounds["risk_assets_max"]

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

        # Enforce risk assets cap: equity(2) + commodity(3) <= risk_max
        risk_total = w_int[2] + w_int[3]
        if risk_total > risk_max:
            excess = risk_total - risk_max
            reduce_eq = min(excess, w_int[2] - mins[2])
            w_int[2] -= reduce_eq
            excess -= reduce_eq
            if excess > 0:
                reduce_com = min(excess, w_int[3] - mins[3])
                w_int[3] -= reduce_com
                excess -= reduce_com
            freed = (risk_total - risk_max) - excess
            if freed > 0:
                for idx in [1, 0]:
                    give = min(freed, maxs[idx] - w_int[idx])
                    w_int[idx] += give
                    freed -= give
                    if freed <= 0:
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
                    if i in [2, 3]:
                        risk_room = risk_max - w_int[2] - w_int[3]
                        add = min(add, risk_room)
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
    risk_max = int_bounds["risk_assets_max"]
    names = ASSETS

    reasons = []

    if w_int.sum() != 100:
        reasons.append(f"sum={w_int.sum()}!=100")

    for i in range(4):
        if w_int[i] < mins[i]:
            reasons.append(f"{names[i]}={w_int[i]}<min={mins[i]}")
        if w_int[i] > maxs[i]:
            reasons.append(f"{names[i]}={w_int[i]}>max={maxs[i]}")

    risk_total = w_int[2] + w_int[3]
    if risk_total > risk_max:
        reasons.append(f"EQUITY+COMMODITY={risk_total}>risk_max={risk_max}")

    if reasons:
        return False, "; ".join(reasons)
    return True, ""


# =============================================================================
# Section 7: Metrics
# =============================================================================

def compute_metrics(w_final, mu, sigma, rf):
    """Compute exp_return, ann_vol, sharpe from final weights."""
    exp_return = w_final @ mu
    ann_vol = math.sqrt(w_final @ sigma @ w_final)
    sharpe = (exp_return - rf) / ann_vol if ann_vol > 1e-12 else 0.0
    return exp_return, ann_vol, sharpe


# =============================================================================
# Section 8: Main Loop + CSV Output
# =============================================================================

def main():
    rows = []

    for risk in RISK_LEVELS:
        for stage in LIFE_STAGES:
            for need in NEEDS:
                lam_base = LAMBDA_MAP[risk]
                lam = lam_base * NEED_LAMBDA_FACTOR[need]  # Adjusted by need
                return_floor = NEED_RETURN_FLOOR[need]  # NOW ACTIVE via P_ret in V3
                gamma_need = GAMMA_NEED[need]    # Need-specific penalty weight

                # V3: compute sigma_target (soft) and sigma_cap (hard)
                sigma_target, sigma_cap = compute_sigma_params(stage, risk)

                # V3: compute reference weights for P_div
                w_ref = compute_w_ref(stage)

                # Per-life-stage cash minimum (hard floor, not relaxed in fallbacks)
                cash_min = get_cash_min(stage, risk, apply_risk_boost=False)

                # --- Solve continuous MVO with fallback chain ---
                commodity_min_used = COMMODITY_MIN_BASE
                commodity_floor_relaxed = False
                fallback_note = ""

                w_cont = solve_mvo_v3(
                    MU, SIGMA, RF, lam, return_floor, gamma_need,
                    sigma_target, sigma_cap, w_ref,
                    commodity_min=COMMODITY_MIN_BASE, cash_min=cash_min
                )

                # Fallback 1: Relax commodity floor to 0%
                if w_cont is None:
                    commodity_min_used = 0.0
                    commodity_floor_relaxed = True
                    w_cont = solve_mvo_v3(
                        MU, SIGMA, RF, lam, return_floor, gamma_need,
                        sigma_target, sigma_cap, w_ref,
                        commodity_min=0.0, cash_min=cash_min
                    )
                    fallback_note = "commodity_min=0"

                # Fallback 2: Mark infeasible but continue
                if w_cont is None:
                    # Use equal weight as placeholder
                    w_cont = np.array([0.25, 0.25, 0.25, 0.25])
                    feasible = False
                    reason = "solver failed after all fallbacks"

                    # Still derive bounds and project for output
                    ib = derive_int_bounds(w_cont, risk, commodity_min_used, cash_min_used=cash_min)
                    w_int = project_to_integer(w_cont, ib)
                    w_final = w_int.astype(float) / 100.0
                    exp_ret, ann_vol, sharpe = compute_metrics(w_final, MU, SIGMA, RF)

                    rows.append({
                        "risk_level": risk,
                        "life_stage": stage,
                        "need": need,
                        "cash_min_pct": ib["cash_min_pct"],
                        "cash_max_pct": ib["cash_max_pct"],
                        "bond_min_pct": ib["bond_min_pct"],
                        "bond_max_pct": ib["bond_max_pct"],
                        "equity_min_pct": ib["equity_min_pct"],
                        "equity_max_pct": ib["equity_max_pct"],
                        "commodity_min_pct": ib["commodity_min_pct"],
                        "commodity_max_pct": ib["commodity_max_pct"],
                        "w_cash_pct": int(w_int[0]),
                        "w_bond_pct": int(w_int[1]),
                        "w_equity_pct": int(w_int[2]),
                        "w_commodity_pct": int(w_int[3]),
                        "lambda_base": lam_base,
                        "lambda": lam,
                        "return_floor": return_floor,
                        "sigma_target": round(sigma_target, 6),
                        "sigma_cap": round(sigma_cap, 6),
                        "exp_return": round(exp_ret, 6),
                        "ann_vol": round(ann_vol, 6),
                        "sharpe_excess_rf": round(sharpe, 6),
                        "feasible": feasible,
                        "infeasible_reason": reason,
                        "commodity_floor_relaxed": commodity_floor_relaxed,
                    })
                    continue

                # --- Derive integer bounds from continuous solution ---
                ib = derive_int_bounds(w_cont, risk, commodity_min_used, cash_min_used=cash_min)

                # --- Project to integer weights ---
                w_int = project_to_integer(w_cont, ib)

                # --- Check feasibility ---
                feasible, reason = check_feasibility(w_int, ib)

                # Fallback repair for integer projection
                if not feasible:
                    # Fallback A: reduce equity_min_pct
                    ib2 = dict(ib)
                    for eq_min_try in range(ib["equity_min_pct"], -1, -1):
                        ib2["equity_min_pct"] = eq_min_try
                        ib2["cash_max_pct"] = max(
                            100 - ib2["bond_min_pct"] - ib2["equity_min_pct"] - ib2["commodity_min_pct"],
                            ib2["cash_min_pct"],
                        )
                        ib2["bond_max_pct"] = max(
                            100 - ib2["cash_min_pct"] - ib2["equity_min_pct"] - ib2["commodity_min_pct"],
                            ib2["bond_min_pct"],
                        )
                        w_int2 = project_to_integer(w_cont, ib2)
                        f2, r2 = check_feasibility(w_int2, ib2)
                        if f2:
                            w_int = w_int2
                            ib = ib2
                            feasible = True
                            reason = f"fallback: equity_min reduced to {eq_min_try}"
                            break

                    # Fallback B: also reduce commodity_min_pct
                    if not feasible:
                        ib3 = dict(ib2)
                        for com_min_try in range(ib["commodity_min_pct"], -1, -1):
                            ib3["commodity_min_pct"] = com_min_try
                            ib3["equity_max_pct"] = ib3["risk_assets_max"] - com_min_try
                            ib3["cash_max_pct"] = max(
                                100 - ib3["bond_min_pct"] - ib3["equity_min_pct"] - ib3["commodity_min_pct"],
                                ib3["cash_min_pct"],
                            )
                            ib3["bond_max_pct"] = max(
                                100 - ib3["cash_min_pct"] - ib3["equity_min_pct"] - ib3["commodity_min_pct"],
                                ib3["bond_min_pct"],
                            )
                            w_int3 = project_to_integer(w_cont, ib3)
                            f3, r3 = check_feasibility(w_int3, ib3)
                            if f3:
                                w_int = w_int3
                                ib = ib3
                                feasible = True
                                reason = f"fallback: equity_min=0, commodity_min reduced to {com_min_try}"
                                break

                    if not feasible:
                        reason = f"infeasible after fallback: {reason}"

                if fallback_note and feasible:
                    reason = f"solver fallback: {fallback_note}" if not reason else f"{reason}; solver fallback: {fallback_note}"

                # --- Compute metrics on final integer weights ---
                w_final = w_int.astype(float) / 100.0
                exp_ret, ann_vol, sharpe = compute_metrics(w_final, MU, SIGMA, RF)

                rows.append({
                    "risk_level": risk,
                    "life_stage": stage,
                    "need": need,
                    "cash_min_pct": ib["cash_min_pct"],
                    "cash_max_pct": ib["cash_max_pct"],
                    "bond_min_pct": ib["bond_min_pct"],
                    "bond_max_pct": ib["bond_max_pct"],
                    "equity_min_pct": ib["equity_min_pct"],
                    "equity_max_pct": ib["equity_max_pct"],
                    "commodity_min_pct": ib["commodity_min_pct"],
                    "commodity_max_pct": ib["commodity_max_pct"],
                    "w_cash_pct": int(w_int[0]),
                    "w_bond_pct": int(w_int[1]),
                    "w_equity_pct": int(w_int[2]),
                    "w_commodity_pct": int(w_int[3]),
                    "lambda_base": lam_base,
                    "lambda": lam,
                    "return_floor": return_floor,
                    "sigma_target": round(sigma_target, 6),
                    "sigma_cap": round(sigma_cap, 6),
                    "exp_return": round(exp_ret, 6),
                    "ann_vol": round(ann_vol, 6),
                    "sharpe_excess_rf": round(sharpe, 6),
                    "feasible": feasible,
                    "infeasible_reason": reason,
                    "commodity_floor_relaxed": commodity_floor_relaxed,
                })

    df = pd.DataFrame(rows)

    # ==========================================================================
    # Section 9: Quality Checks
    # ==========================================================================
    print("=" * 60)
    print("QUALITY CHECKS (V3 — Classic Utility + Penalties)")
    print("=" * 60)

    n_total = len(df)
    n_feasible = df["feasible"].sum()
    print(f"Total rows: {n_total}")
    print(f"Feasible: {n_feasible} / {n_total} ({n_feasible/n_total*100:.1f}%)")

    # Check sum = 100
    weight_cols = ["w_cash_pct", "w_bond_pct", "w_equity_pct", "w_commodity_pct"]
    df["_sum"] = df[weight_cols].sum(axis=1)
    bad_sum = df[df["_sum"] != 100]
    if len(bad_sum) > 0:
        print(f"\nERROR: {len(bad_sum)} rows have sum != 100:")
        print(bad_sum[["risk_level", "life_stage", "need", "_sum"]].head(10).to_string())
    else:
        print("All rows sum to 100: OK")

    # Check bounds
    bound_violations = 0
    for _, row in df.iterrows():
        for asset, prefix in [("cash", "w_cash_pct"), ("bond", "w_bond_pct"),
                               ("equity", "w_equity_pct"), ("commodity", "w_commodity_pct")]:
            w = row[prefix]
            lo = row[f"{asset}_min_pct"]
            hi = row[f"{asset}_max_pct"]
            if w < lo or w > hi:
                bound_violations += 1
    if bound_violations > 0:
        print(f"\nERROR: {bound_violations} bound violations found")
    else:
        print("All weights within bounds: OK")

    # Check risk assets cap
    risk_violations = 0
    risk_assets_max_pct = math.floor(RISK_ASSETS_MAX_BASE * 100)
    for _, row in df.iterrows():
        risk_total = row["w_equity_pct"] + row["w_commodity_pct"]
        if risk_total > risk_assets_max_pct:
            risk_violations += 1
    if risk_violations > 0:
        print(f"\nERROR: {risk_violations} risk assets cap violations found")
    else:
        print(f"All risk assets cap constraints met (<= {risk_assets_max_pct}%): OK")

    # Check per-life-stage cash floor compliance
    cash_floor_violations = 0
    for _, row in df.iterrows():
        floor_pct = CASH_MIN_BY_STAGE[row["life_stage"]]
        if row["w_cash_pct"] < floor_pct:
            cash_floor_violations += 1
    if cash_floor_violations > 0:
        print(f"\nERROR: {cash_floor_violations} cash floor violations found")
    else:
        print("All cash weights meet life-stage floor: OK")

    # V3: Check sigma_cap compliance (hard constraint)
    sigma_cap_violations = 0
    for _, row in df.iterrows():
        if row["ann_vol"] > row["sigma_cap"] + 0.005:  # 0.5% tolerance for integer rounding
            sigma_cap_violations += 1
    if sigma_cap_violations > 0:
        print(f"\nERROR: {sigma_cap_violations} sigma_cap violations (ann_vol > sigma_cap + 0.5%)")
    else:
        print("All portfolio volatilities within sigma_cap (with 0.5% tolerance): OK")

    # V3: Check sigma_target adherence (soft, informational)
    sigma_target_far = 0
    for _, row in df.iterrows():
        if abs(row["ann_vol"] - row["sigma_target"]) > 0.02:  # 2% tolerance
            sigma_target_far += 1
    if sigma_target_far > 0:
        print(f"INFO: {sigma_target_far} rows have ann_vol more than 2% from sigma_target (soft penalty)")

    # V3: Distinct solutions count
    distinct_count = df.groupby(weight_cols).ngroups
    print(f"\nDistinct weight combinations: {distinct_count} / {n_total}")
    if distinct_count <= 35:
        print("WARNING: Need dimension may not be producing distinct solutions (expected >35)")
    elif distinct_count >= 100:
        print("Excellent: Near-full distinctness achieved")
    else:
        print(f"Good: {distinct_count} distinct solutions (V2 had ~35)")

    # V3: Commodity floor relaxation summary
    n_relaxed = df["commodity_floor_relaxed"].sum()
    print(f"\nCommodity floor relaxed: {n_relaxed} / {n_total}")

    # V3: Return floor adherence by need
    print("\nReturn floor adherence by need:")
    for need_name in NEEDS:
        subset = df[df["need"] == need_name]
        r_floor = NEED_RETURN_FLOOR[need_name]
        below_floor = (subset["exp_return"] < r_floor).sum()
        print(f"  {need_name} (floor={r_floor:.1%}): {below_floor}/{len(subset)} below floor")

    # Show infeasible rows
    infeasible = df[df["feasible"] == False]
    if len(infeasible) > 0:
        print(f"\nINFEASIBLE ROWS ({len(infeasible)}):")
        cols_show = ["risk_level", "life_stage", "need", "w_cash_pct", "w_bond_pct",
                     "w_equity_pct", "w_commodity_pct", "infeasible_reason"]
        print(infeasible[cols_show].head(10).to_string())
    else:
        print("\nNo infeasible rows.")

    # Drop helper column
    df.drop(columns=["_sum"], inplace=True)

    # Output CSV
    output_path = "mvo_105_weights_saa_v3.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nOutput file: {output_path}")
    print(f"Shape: {df.shape}")
    print("=" * 60)


if __name__ == "__main__":
    main()
