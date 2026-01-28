#!/usr/bin/env python3
"""
MVO 105 SAA Integer Weights Generator
Generate 105 SAA configurations (5 risk × 7 life stages × 3 needs)
with integer bounds and integer percentage weights.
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

# Risk level -> lambda (mid-value)
LAMBDA_MAP = {"C1": 8.5, "C2": 5.5, "C3": 3.5, "C4": 2.5, "C5": 1.5}

# Need -> return floor
NEED_RETURN_FLOOR = {"保值": 0.03, "增值": 0.07, "传承": 0.05}

# Life stage base constraints
STAGE_BASE = {
    "刚毕业":   {"cash_min": 0.03, "bond_min": 0.10, "risk_cap": 0.85, "com_cap": 0.20},
    "单身青年": {"cash_min": 0.03, "bond_min": 0.15, "risk_cap": 0.80, "com_cap": 0.20},
    "二人世界": {"cash_min": 0.05, "bond_min": 0.20, "risk_cap": 0.75, "com_cap": 0.18},
    "小孩学前": {"cash_min": 0.08, "bond_min": 0.25, "risk_cap": 0.65, "com_cap": 0.15},
    "小孩成年前": {"cash_min": 0.10, "bond_min": 0.35, "risk_cap": 0.55, "com_cap": 0.15},
    "子女成年": {"cash_min": 0.12, "bond_min": 0.45, "risk_cap": 0.45, "com_cap": 0.20},
    "退休":     {"cash_min": 0.15, "bond_min": 0.55, "risk_cap": 0.30, "com_cap": 0.25},
}

# Risk level adjustments (V1: cash_min for C4/C5 aligned with C3; no further downshift)
CASH_MIN_ADJ = {"C1": 0.10, "C2": 0.06, "C3": 0.0, "C4": 0.0, "C5": 0.0}
RISK_CAP_ADJ = {"C1": -0.25, "C2": -0.15, "C3": 0.0, "C4": 0.10, "C5": 0.20}
COM_CAP_ADJ = {"C1": -0.05, "C2": -0.03, "C3": 0.0, "C4": 0.03, "C5": 0.05}

# Need adjustments
COM_NEED_ADJ = {"保值": 0.03, "增值": -0.02, "传承": 0.01}
RISK_NEED_ADJ = {"保值": 0.0, "增值": 0.05, "传承": 0.0}

# Equity min for 增值 need, per stage
EQUITY_MIN_STAGE_FOR_GROWTH = {
    "刚毕业": 0.35, "单身青年": 0.35, "二人世界": 0.35,
    "小孩学前": 0.30, "小孩成年前": 0.25, "子女成年": 0.20, "退休": 0.10,
}

# Soft penalty weight for return floor
PENALTY = 200


# =============================================================================
# Section 2: Constraint Builder
# =============================================================================

def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def build_constraints(risk, stage, need):
    """Build continuous constraints for a given (risk, stage, need) combo."""
    sb = STAGE_BASE[stage]

    cash_min = clamp(sb["cash_min"] + CASH_MIN_ADJ[risk], 0.0, 1.0)
    bond_min = sb["bond_min"]
    risk_assets_cap = clamp(
        sb["risk_cap"] + RISK_CAP_ADJ[risk] + RISK_NEED_ADJ[need], 0.0, 1.0
    )
    commodity_cap = clamp(
        sb["com_cap"] + COM_CAP_ADJ[risk] + COM_NEED_ADJ[need], 0.05, 0.35
    )
    commodity_cap = min(commodity_cap, risk_assets_cap)

    if need == "增值":
        equity_min = EQUITY_MIN_STAGE_FOR_GROWTH[stage]
    else:
        equity_min = 0.10

    commodity_min = 0.05

    # Feasibility fallback: sum of mins must <= 1
    total_min = cash_min + bond_min + equity_min + commodity_min
    if total_min > 1.0:
        excess = total_min - 1.0
        # First reduce equity_min
        reduce_eq = min(excess, equity_min)
        equity_min -= reduce_eq
        excess -= reduce_eq
        # Then reduce bond_min
        if excess > 0:
            reduce_bd = min(excess, bond_min)
            bond_min -= reduce_bd
            excess -= reduce_bd

    return {
        "cash_min": cash_min,
        "bond_min": bond_min,
        "equity_min": equity_min,
        "commodity_min": commodity_min,
        "commodity_cap": commodity_cap,
        "risk_assets_cap": risk_assets_cap,
    }


# =============================================================================
# Section 3: Continuous MVO Solver
# =============================================================================

def solve_mvo(mu, sigma, lam, return_floor, cons):
    """Solve continuous MVO with soft return-floor penalty via SLSQP."""
    n = len(mu)

    def objective(w):
        ret = w @ mu
        risk = w @ sigma @ w
        utility = ret - 0.5 * lam * risk
        shortfall = max(0.0, return_floor - ret)
        return -(utility - PENALTY * shortfall ** 2)

    # Bounds per asset — ensure lower <= upper
    eq_upper = max(cons["equity_min"], cons["risk_assets_cap"])
    com_upper = max(cons["commodity_min"], cons["commodity_cap"])

    bounds = [
        (cons["cash_min"], 1.0),
        (cons["bond_min"], 1.0),
        (cons["equity_min"], eq_upper),
        (cons["commodity_min"], com_upper),
    ]

    # Capture risk_assets_cap for lambda closure
    rac = cons["risk_assets_cap"]

    # Constraints
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        # risk assets cap: equity + commodity <= risk_assets_cap
        {"type": "ineq", "fun": lambda w: rac - w[2] - w[3]},
    ]

    # Initial guess: start from mins, then distribute remainder to cash/bond
    x0 = np.array([bounds[i][0] for i in range(n)])
    remainder = 1.0 - x0.sum()
    if remainder > 0:
        # Split remainder between cash and bond
        x0[0] += remainder * 0.5
        x0[1] += remainder * 0.5
    elif remainder < 0:
        # Over-allocated; scale down proportionally
        x0 = x0 / x0.sum()

    # Clip to bounds
    for i in range(n):
        x0[i] = clamp(x0[i], bounds[i][0], bounds[i][1])

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-12},
    )

    w = result.x
    # Ensure non-negative and re-normalize
    w = np.maximum(w, 0.0)
    w = w / w.sum()

    return w


# =============================================================================
# Section 4: Integer Bounds Computation
# =============================================================================

def _safe_ceil(x):
    """Ceil with floating-point tolerance (e.g. 55.0000001 -> 55, not 56)."""
    rounded = round(x, 8)
    return math.ceil(rounded)


def _safe_floor(x):
    """Floor with floating-point tolerance (e.g. 4.9999999 -> 5, not 4)."""
    rounded = round(x, 8)
    return math.floor(rounded)


def compute_int_bounds(cons):
    """Convert continuous constraints to 8 integer percentage bounds."""
    risk_assets_cap = cons["risk_assets_cap"]
    commodity_cap = cons["commodity_cap"]
    cash_min = cons["cash_min"]
    bond_min = cons["bond_min"]
    equity_min = cons["equity_min"]
    commodity_min = cons["commodity_min"]

    RISK_ASSETS_MAX = _safe_floor(risk_assets_cap * 100)

    COMMODITY_min_pct = 5
    COMMODITY_max_pct = _safe_floor(commodity_cap * 100)
    # Ensure commodity max >= min
    COMMODITY_max_pct = max(COMMODITY_max_pct, COMMODITY_min_pct)

    EQUITY_min_pct = _safe_ceil(equity_min * 100)
    EQUITY_max_pct = RISK_ASSETS_MAX - COMMODITY_min_pct

    # If equity max < equity min, adjust
    if EQUITY_max_pct < EQUITY_min_pct:
        EQUITY_min_pct = EQUITY_max_pct
    if EQUITY_max_pct < 0:
        EQUITY_max_pct = 0
        EQUITY_min_pct = 0
        # Also relax commodity min if needed
        COMMODITY_min_pct = max(0, RISK_ASSETS_MAX)

    CASH_min_pct = _safe_ceil(cash_min * 100)
    BOND_min_pct = _safe_ceil(bond_min * 100)

    # Residual upper bounds
    CASH_max_pct = 100 - BOND_min_pct - EQUITY_min_pct - COMMODITY_min_pct
    BOND_max_pct = 100 - CASH_min_pct - EQUITY_min_pct - COMMODITY_min_pct

    # Consistency: max >= min
    CASH_max_pct = max(CASH_max_pct, CASH_min_pct)
    BOND_max_pct = max(BOND_max_pct, BOND_min_pct)

    return {
        "cash_min_pct": CASH_min_pct,
        "cash_max_pct": CASH_max_pct,
        "bond_min_pct": BOND_min_pct,
        "bond_max_pct": BOND_max_pct,
        "equity_min_pct": EQUITY_min_pct,
        "equity_max_pct": EQUITY_max_pct,
        "commodity_min_pct": COMMODITY_min_pct,
        "commodity_max_pct": COMMODITY_max_pct,
        "risk_assets_max": RISK_ASSETS_MAX,
    }


# =============================================================================
# Section 5: Integer Weight Projection
# =============================================================================

def largest_remainder(w_cont_pct, total=100):
    """Largest Remainder method to round to integers summing to total."""
    floors = np.floor(w_cont_pct).astype(int)
    remainders = w_cont_pct - floors
    deficit = total - floors.sum()

    # Distribute deficit to assets with largest remainders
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
                # Take from others (prefer those above their min, largest first)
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
                # Give to others (prefer those below their max, smallest first)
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
            # Reduce equity first, then commodity
            reduce_eq = min(excess, w_int[2] - mins[2])
            w_int[2] -= reduce_eq
            excess -= reduce_eq
            if excess > 0:
                reduce_com = min(excess, w_int[3] - mins[3])
                w_int[3] -= reduce_com
                excess -= reduce_com
            # Redistribute to cash/bond
            freed = (risk_total - risk_max) - excess
            if freed > 0:
                # Prefer bond, then cash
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
                # Add to asset with most room (max - current)
                rooms = [(maxs[i] - w_int[i], i) for i in range(4)]
                rooms.sort(reverse=True)
                for _, i in rooms:
                    add = min(diff, maxs[i] - w_int[i])
                    # Also check risk cap for equity/commodity
                    if i in [2, 3]:
                        risk_room = risk_max - w_int[2] - w_int[3]
                        add = min(add, risk_room)
                    w_int[i] += add
                    diff -= add
                    if diff <= 0:
                        break
            else:
                # Remove from asset with most excess (current - min)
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
# Section 6: Metrics
# =============================================================================

def compute_metrics(w_final, mu, sigma, rf):
    """Compute exp_return, ann_vol, sharpe from final weights."""
    exp_return = w_final @ mu
    ann_vol = math.sqrt(w_final @ sigma @ w_final)
    sharpe = (exp_return - rf) / ann_vol if ann_vol > 1e-12 else 0.0
    return exp_return, ann_vol, sharpe


# =============================================================================
# Section 7 & 8: Main Loop + CSV Output
# =============================================================================

def main():
    rows = []

    for risk in RISK_LEVELS:
        for stage in LIFE_STAGES:
            for need in NEEDS:
                lam = LAMBDA_MAP[risk]
                return_floor = NEED_RETURN_FLOOR[need]

                # Build constraints
                cons = build_constraints(risk, stage, need)

                # Solve continuous MVO
                w_cont = solve_mvo(MU, SIGMA, lam, return_floor, cons)

                # Compute integer bounds
                ib = compute_int_bounds(cons)

                # Project to integer weights
                w_int = project_to_integer(w_cont, ib)

                # Check feasibility
                feasible, reason = check_feasibility(w_int, ib)

                # If not feasible, attempt fallback repair
                if not feasible:
                    # Fallback 1: reduce equity_min_pct
                    ib2 = dict(ib)
                    for eq_min_try in range(ib["equity_min_pct"], -1, -1):
                        ib2["equity_min_pct"] = eq_min_try
                        # Recalc dependent bounds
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

                    # Fallback 2: also reduce commodity_min_pct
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

                # Compute metrics on final integer weights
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
                    "lambda": lam,
                    "return_floor": return_floor,
                    "exp_return": round(exp_ret, 6),
                    "ann_vol": round(ann_vol, 6),
                    "sharpe_excess_rf": round(sharpe, 6),
                    "feasible": feasible,
                    "infeasible_reason": reason,
                })

    df = pd.DataFrame(rows)

    # ==========================================================================
    # Section 9: Quality Checks
    # ==========================================================================
    print("=" * 60)
    print("QUALITY CHECKS")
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
    for _, row in df.iterrows():
        risk_total = row["w_equity_pct"] + row["w_commodity_pct"]
        risk_max = row["equity_max_pct"] + row["commodity_min_pct"]
        # Use computed risk_assets_max from bounds
        # equity_max_pct = risk_assets_max - commodity_min_pct
        # so risk_assets_max = equity_max_pct + commodity_min_pct
        if risk_total > row["equity_max_pct"] + row["commodity_min_pct"]:
            risk_violations += 1
    if risk_violations > 0:
        print(f"\nERROR: {risk_violations} risk assets cap violations found")
    else:
        print("All risk assets cap constraints met: OK")

    # Show infeasible rows
    infeasible = df[df["feasible"] == False]
    if len(infeasible) > 0:
        print(f"\nINFEASIBLE ROWS ({len(infeasible)}):")
        cols_show = ["risk_level", "life_stage", "need", "w_cash_pct", "w_bond_pct",
                     "w_equity_pct", "w_commodity_pct", "infeasible_reason"]
        print(infeasible[cols_show].head(10).to_string())
    else:
        print("No infeasible rows.")

    # Drop helper column
    df.drop(columns=["_sum"], inplace=True)

    # Output CSV
    output_path = "mvo_105_weights_saa_int_bounds_plus.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nOutput file: {output_path}")
    print(f"Shape: {df.shape}")
    print("=" * 60)


if __name__ == "__main__":
    main()
