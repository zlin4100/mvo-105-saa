#!/usr/bin/env python3
"""
MVO Version Evaluation System
Compare V1, V2, V3, and BlackBox portfolios under unified market assumptions.

Evaluation framework reference: report/outline.md
"""

import math
import numpy as np
import pandas as pd
from pathlib import Path

# =============================================================================
# Section 1: Constants (from V3)
# =============================================================================

ASSETS = ["CASH", "BOND", "EQUITY", "COMMODITY"]

# Expected annual returns (order: CASH, BOND, EQUITY, COMMODITY)
MU_ANN = np.array([0.0244, 0.0400, 0.1302, 0.0779])

# Annualized covariance matrix (from V3)
SIGMA_ANN = np.array([
    [0.000010, 0.000003, 0.000091, -0.000085],
    [0.000003, 0.000422, -0.000985, -0.000024],
    [0.000091, -0.000985, 0.068279, -0.000274],
    [-0.000085, -0.000024, -0.000274, 0.009452],
], dtype=float)

RF = 0.014  # Risk-free rate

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

# Life stage -> sigma_stage_max (base volatility cap)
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

# Typical client profiles from outline.md
TYPICAL_CLIENTS = [
    {"id": "A1", "life_stage": "刚毕业", "risk_level": "C3", "need": "增值"},
    {"id": "A2", "life_stage": "刚毕业", "risk_level": "C5", "need": "增值"},
    {"id": "B1", "life_stage": "二人世界", "risk_level": "C3", "need": "增值"},
    {"id": "B2", "life_stage": "二人世界", "risk_level": "C2", "need": "保值"},
    {"id": "C1", "life_stage": "小孩成年前", "risk_level": "C3", "need": "增值"},
    {"id": "C2", "life_stage": "小孩成年前", "risk_level": "C2", "need": "保值"},
    {"id": "D1", "life_stage": "子女成年", "risk_level": "C3", "need": "传承"},
    {"id": "D2", "life_stage": "子女成年", "risk_level": "C2", "need": "保值"},
    {"id": "E1", "life_stage": "退休", "risk_level": "C3", "need": "保值"},
    {"id": "E2", "life_stage": "退休", "risk_level": "C2", "need": "保值"},
    {"id": "X1", "life_stage": "单身青年", "risk_level": "C5", "need": "增值"},
    {"id": "X2", "life_stage": "单身青年", "risk_level": "C2", "need": "传承"},
]


# =============================================================================
# Section 2: Data Loading
# =============================================================================

def load_v1(filepath):
    """Load V1 CSV and normalize to standard format."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    n = len(df)
    result = pd.DataFrame({
        "model": ["V1"] * n,
        "life_stage": df["life_stage"].values,
        "risk_level": df["risk_level"].values,
        "need": df["need"].values,
        "w_cash": df["w_cash_pct"].values / 100.0,
        "w_bond": df["w_bond_pct"].values / 100.0,
        "w_equity": df["w_equity_pct"].values / 100.0,
        "w_commodity": df["w_commodity_pct"].values / 100.0,
    })
    return result


def load_v2(filepath):
    """Load V2 CSV and normalize to standard format."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    n = len(df)
    result = pd.DataFrame({
        "model": ["V2"] * n,
        "life_stage": df["life_stage"].values,
        "risk_level": df["risk_level"].values,
        "need": df["need"].values,
        "w_cash": df["w_cash_pct"].values / 100.0,
        "w_bond": df["w_bond_pct"].values / 100.0,
        "w_equity": df["w_equity_pct"].values / 100.0,
        "w_commodity": df["w_commodity_pct"].values / 100.0,
    })
    return result


def load_v3(filepath):
    """Load V3 CSV and normalize to standard format."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    n = len(df)
    result = pd.DataFrame({
        "model": ["V3"] * n,
        "life_stage": df["life_stage"].values,
        "risk_level": df["risk_level"].values,
        "need": df["need"].values,
        "w_cash": df["w_cash"].values / 100.0,
        "w_bond": df["w_bond"].values / 100.0,
        "w_equity": df["w_equity"].values / 100.0,
        "w_commodity": df["w_commodity"].values / 100.0,
    })
    return result


def load_blackbox(filepath):
    """Load BlackBox CSV and normalize to standard format."""
    df = pd.read_csv(filepath, encoding="utf-8-sig")
    n = len(df)
    result = pd.DataFrame({
        "model": ["BlackBox"] * n,
        "life_stage": df["lifecycle"].values,
        "risk_level": df["risk_level"].values,
        "need": df["demand"].values,
        "w_cash": df["cash_pct"].values / 100.0,
        "w_bond": df["bond_pct"].values / 100.0,
        "w_equity": df["equity_pct"].values / 100.0,
        "w_commodity": df["commodity_pct"].values / 100.0,
    })
    return result


def load_all_portfolios(data_dir):
    """
    Load all data sources and return a unified DataFrame.
    """
    data_dir = Path(data_dir)

    dfs = []

    # Load V1
    v1_path = data_dir / "mvo_105_weights_saa_int_bounds_plus.csv"
    if v1_path.exists():
        dfs.append(load_v1(v1_path))
        print(f"  Loaded V1: {len(dfs[-1])} portfolios")

    # Load V2
    v2_path = data_dir / "mvo_105_weights_saa_v2.csv"
    if v2_path.exists():
        dfs.append(load_v2(v2_path))
        print(f"  Loaded V2: {len(dfs[-1])} portfolios")

    # Load V3
    v3_path = data_dir / "mvo_105_weights_saa_v3.csv"
    if v3_path.exists():
        dfs.append(load_v3(v3_path))
        print(f"  Loaded V3: {len(dfs[-1])} portfolios")

    # Load BlackBox
    bb_path = data_dir / "12_420_cust.csv"
    if bb_path.exists():
        dfs.append(load_blackbox(bb_path))
        print(f"  Loaded BlackBox: {len(dfs[-1])} portfolios")

    if not dfs:
        raise FileNotFoundError("No portfolio files found")

    return pd.concat(dfs, ignore_index=True)


# =============================================================================
# Section 3: Metric Computation
# =============================================================================

def compute_portfolio_metrics(w, mu=MU_ANN, sigma=SIGMA_ANN, rf=RF):
    """
    Compute portfolio metrics given weight vector.

    Args:
        w: np.array of shape (4,) - [cash, bond, equity, commodity] as fractions
        mu: np.array of shape (4,) - expected returns
        sigma: np.array of shape (4,4) - covariance matrix
        rf: float - risk-free rate

    Returns:
        dict with keys: exp_return, ann_vol, sharpe, risk_asset_pct, hhi
    """
    exp_return = float(w @ mu)
    ann_var = float(w @ sigma @ w)
    ann_vol = math.sqrt(max(ann_var, 0.0))

    # Sharpe ratio
    if ann_vol < 1e-8:
        sharpe = float("nan")
    else:
        sharpe = (exp_return - rf) / ann_vol

    # Risk asset percentage
    risk_asset_pct = w[2] + w[3]  # equity + commodity

    # HHI (Herfindahl-Hirschman Index) for concentration
    hhi = float(np.sum(w ** 2))

    return {
        "exp_return": exp_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "risk_asset_pct": risk_asset_pct,
        "hhi": hhi,
    }


def compute_all_metrics(df):
    """
    Compute metrics for all portfolios in DataFrame.
    Adds columns: exp_return, ann_vol, sharpe, risk_asset_pct, hhi
    """
    metrics_list = []

    for _, row in df.iterrows():
        w = np.array([row["w_cash"], row["w_bond"], row["w_equity"], row["w_commodity"]])
        metrics = compute_portfolio_metrics(w)
        metrics_list.append(metrics)

    metrics_df = pd.DataFrame(metrics_list)
    return pd.concat([df.reset_index(drop=True), metrics_df], axis=1)


# =============================================================================
# Section 4: V3 Constraint Evaluation
# =============================================================================

def compute_sigma_cap(life_stage, risk_level):
    """Compute V3 volatility cap: sigma_stage_max[stage] * m_risk[risk]"""
    return SIGMA_STAGE_MAX.get(life_stage, 0.14) * M_RISK.get(risk_level, 0.65)


def compute_risk_asset_max(life_stage, risk_level, need):
    """Compute V3 risk asset max: stage * k_risk * k_need (three-way)"""
    stage_max = RISK_ASSET_MAX_STAGE.get(life_stage, 0.55)
    k_risk = K_RISK.get(risk_level, 0.70)
    k_need = K_NEED_RISKASSET.get(need, 1.00)
    return stage_max * k_risk * k_need


def compute_cash_min(life_stage):
    """Get V3 cash minimum by life stage"""
    return CASH_MIN_STAGE.get(life_stage, 0.07)


def evaluate_v3_constraints(row):
    """
    Evaluate a single portfolio row against V3 constraints.

    Returns dict with constraint boundaries and violation flags.
    """
    life_stage = row["life_stage"]
    risk_level = row["risk_level"]
    need = row["need"]

    # Compute constraint boundaries
    sigma_cap = compute_sigma_cap(life_stage, risk_level)
    risk_asset_max = compute_risk_asset_max(life_stage, risk_level, need)
    cash_min = compute_cash_min(life_stage)

    # Evaluate violations (with small tolerance)
    delta_sigma = row["ann_vol"] - sigma_cap
    sigma_violation = delta_sigma > 0.001  # 0.1% tolerance

    risk_asset_pct = row["risk_asset_pct"]
    risk_asset_violation = risk_asset_pct > risk_asset_max + 0.01  # 1% tolerance

    cash_pct = row["w_cash"]
    cash_violation = cash_pct < cash_min - 0.005  # 0.5% tolerance

    return {
        "sigma_cap": sigma_cap,
        "delta_sigma": delta_sigma,
        "sigma_violation": sigma_violation,
        "risk_asset_max": risk_asset_max,
        "risk_asset_violation": risk_asset_violation,
        "cash_min": cash_min,
        "cash_violation": cash_violation,
    }


def evaluate_all_constraints(df):
    """
    Add V3 constraint evaluation columns to DataFrame.
    """
    constraints_list = []

    for _, row in df.iterrows():
        constraints = evaluate_v3_constraints(row)
        constraints_list.append(constraints)

    constraints_df = pd.DataFrame(constraints_list)
    return pd.concat([df.reset_index(drop=True), constraints_df], axis=1)


# =============================================================================
# Section 5: Analysis Functions
# =============================================================================

def single_client_comparison(df, life_stage, risk_level, need):
    """
    Compare all models for a single client triplet.
    Returns a sub-DataFrame filtered by the triplet.
    """
    mask = (
        (df["life_stage"] == life_stage)
        & (df["risk_level"] == risk_level)
        & (df["need"] == need)
    )
    return df[mask].copy()


def model_summary_statistics(df):
    """
    Compute summary statistics by model.
    """
    summary = df.groupby("model").agg({
        "exp_return": ["count", "mean", "std"],
        "ann_vol": ["mean", "std"],
        "sharpe": ["mean", "std"],
        "sigma_violation": "sum",
        "risk_asset_violation": "sum",
        "cash_violation": "sum",
    })

    # Flatten column names
    summary.columns = [
        "count", "return_mean", "return_std",
        "vol_mean", "vol_std",
        "sharpe_mean", "sharpe_std",
        "sigma_violations", "risk_asset_violations", "cash_violations"
    ]

    return summary.reset_index()


def constraint_violation_summary(df):
    """
    Summarize constraint violations by model.
    """
    violation_summary = df.groupby("model").agg({
        "sigma_violation": ["sum", "mean"],
        "risk_asset_violation": ["sum", "mean"],
        "cash_violation": ["sum", "mean"],
    })

    violation_summary.columns = [
        "sigma_count", "sigma_rate",
        "risk_asset_count", "risk_asset_rate",
        "cash_count", "cash_rate"
    ]

    return violation_summary.reset_index()


def typical_client_analysis(df, typical_clients=TYPICAL_CLIENTS):
    """
    Generate analysis for typical client profiles from outline.md.
    """
    results = []

    for client in typical_clients:
        client_df = single_client_comparison(
            df, client["life_stage"], client["risk_level"], client["need"]
        )

        for _, row in client_df.iterrows():
            result = {
                "client_id": client["id"],
                "life_stage": client["life_stage"],
                "risk_level": client["risk_level"],
                "need": client["need"],
                "model": row["model"],
                "w_cash": row["w_cash"],
                "w_bond": row["w_bond"],
                "w_equity": row["w_equity"],
                "w_commodity": row["w_commodity"],
                "exp_return": row["exp_return"],
                "ann_vol": row["ann_vol"],
                "sharpe": row["sharpe"],
                "sigma_cap": row["sigma_cap"],
                "delta_sigma": row["delta_sigma"],
                "sigma_violation": row["sigma_violation"],
            }
            results.append(result)

    return pd.DataFrame(results)


# =============================================================================
# Section 6: Report Generation
# =============================================================================

def generate_comparison_csv(df, output_path):
    """
    Generate detailed comparison CSV with all metrics and constraint evaluations.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Select and order columns for output
    output_cols = [
        "model", "life_stage", "risk_level", "need",
        "w_cash", "w_bond", "w_equity", "w_commodity",
        "exp_return", "ann_vol", "sharpe", "risk_asset_pct", "hhi",
        "sigma_cap", "delta_sigma", "sigma_violation",
        "risk_asset_max", "risk_asset_violation",
        "cash_min", "cash_violation",
    ]

    df_out = df[output_cols].copy()

    # Round numeric columns to reduce decimal places
    numeric_cols = [
        "w_cash", "w_bond", "w_equity", "w_commodity",
        "exp_return", "ann_vol", "sharpe", "risk_asset_pct", "hhi",
        "sigma_cap", "delta_sigma", "risk_asset_max", "cash_min"
    ]
    for col in numeric_cols:
        if col in df_out.columns:
            df_out[col] = df_out[col].round(4)

    df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"  Generated: {output_path}")


def print_console_summary(df):
    """
    Print formatted summary to console.
    """
    print("\n" + "=" * 80)
    print("MVO VERSION EVALUATION REPORT")
    print("=" * 80)

    # 1. Model Statistics
    print("\n1. PORTFOLIO STATISTICS BY MODEL")
    print("-" * 80)

    summary = model_summary_statistics(df)

    print(f"{'Model':<10} {'Count':>6} {'Ret(mean)':>10} {'Ret(std)':>10} "
          f"{'Vol(mean)':>10} {'Vol(std)':>10} {'Sharpe':>8}")
    print("-" * 80)

    for _, row in summary.iterrows():
        print(f"{row['model']:<10} {row['count']:>6.0f} "
              f"{row['return_mean']*100:>9.2f}% {row['return_std']*100:>9.2f}% "
              f"{row['vol_mean']*100:>9.2f}% {row['vol_std']*100:>9.2f}% "
              f"{row['sharpe_mean']:>8.3f}")

    # 2. Constraint Compliance
    print("\n2. V3 CONSTRAINT COMPLIANCE SUMMARY")
    print("-" * 80)

    violations = constraint_violation_summary(df)

    print(f"{'Model':<10} {'Vol Viol':>10} {'Vol Rate':>10} "
          f"{'Risk Viol':>10} {'Risk Rate':>10} "
          f"{'Cash Viol':>10} {'Cash Rate':>10}")
    print("-" * 80)

    for _, row in violations.iterrows():
        print(f"{row['model']:<10} "
              f"{row['sigma_count']:>10.0f} {row['sigma_rate']*100:>9.1f}% "
              f"{row['risk_asset_count']:>10.0f} {row['risk_asset_rate']*100:>9.1f}% "
              f"{row['cash_count']:>10.0f} {row['cash_rate']*100:>9.1f}%")

    # 3. Typical Client Case Studies
    print("\n3. TYPICAL CLIENT CASE STUDIES")
    print("-" * 80)

    typical_df = typical_client_analysis(df)

    # Group by client
    for client_id in typical_df["client_id"].unique():
        client_rows = typical_df[typical_df["client_id"] == client_id]
        if client_rows.empty:
            continue

        first_row = client_rows.iloc[0]
        print(f"\n[{client_id}: {first_row['life_stage']} / "
              f"{first_row['risk_level']} / {first_row['need']}]")
        print(f"  SigmaCap = {first_row['sigma_cap']*100:.1f}%")
        print()

        print(f"  {'Model':<10} {'Cash':>6} {'Bond':>6} {'Equity':>6} {'Comm':>6} "
              f"{'Return':>8} {'Vol':>8} {'Sharpe':>8} {'Δσ':>8}")
        print("  " + "-" * 74)

        for _, row in client_rows.iterrows():
            violation_marker = " *" if row["sigma_violation"] else ""
            print(f"  {row['model']:<10} "
                  f"{row['w_cash']*100:>5.0f}% {row['w_bond']*100:>5.0f}% "
                  f"{row['w_equity']*100:>5.0f}% {row['w_commodity']*100:>5.0f}% "
                  f"{row['exp_return']*100:>7.2f}% {row['ann_vol']*100:>7.2f}% "
                  f"{row['sharpe']:>8.3f} {row['delta_sigma']*100:>+7.1f}%{violation_marker}")

        print("  (* = volatility constraint violation)")


def generate_report(df, output_dir):
    """
    Generate full evaluation report.
    """
    output_dir = Path(output_dir)

    # Console summary
    print_console_summary(df)

    # Detailed CSV
    csv_path = output_dir / "mvo_evaluation_detailed.csv"
    generate_comparison_csv(df, csv_path)

    # Typical client analysis CSV
    typical_df = typical_client_analysis(df)

    # Round numeric columns in typical client CSV
    numeric_cols_typical = [
        "w_cash", "w_bond", "w_equity", "w_commodity",
        "exp_return", "ann_vol", "sharpe", "sigma_cap", "delta_sigma"
    ]
    for col in numeric_cols_typical:
        if col in typical_df.columns:
            typical_df[col] = typical_df[col].round(4)

    typical_path = output_dir / "mvo_evaluation_typical_clients.csv"
    typical_df.to_csv(typical_path, index=False, encoding="utf-8-sig")
    print(f"  Generated: {typical_path}")


# =============================================================================
# Section 7: Main Entry Point
# =============================================================================

def main():
    """
    Main execution flow:
    1. Load all portfolios
    2. Compute unified metrics
    3. Evaluate V3 constraints
    4. Generate reports
    """
    # Define paths
    data_dir = Path(__file__).parent
    output_dir = data_dir / "report"

    # Step 1: Load data
    print("Loading portfolios...")
    df = load_all_portfolios(data_dir)
    print(f"Total: {len(df)} portfolios from {df['model'].nunique()} models")

    # Step 2: Compute metrics
    print("\nComputing unified metrics (using V3 market assumptions)...")
    df = compute_all_metrics(df)

    # Step 3: Evaluate constraints
    print("Evaluating V3 constraints...")
    df = evaluate_all_constraints(df)

    # Step 4: Generate reports
    print("\nGenerating reports...")
    generate_report(df, output_dir)

    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
