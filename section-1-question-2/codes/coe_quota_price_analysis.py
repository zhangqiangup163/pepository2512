#!/usr/bin/env python3
"""
COE quota–price analysis and elasticity estimation for Categories A & B.

Requirements:
    pip install pandas numpy scikit-learn matplotlib
"""

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ---------------------------------------------------------------------
# 1. Filepaths & configuration
# ---------------------------------------------------------------------

DATA_DIR = Path("data")
COE_CSV_PATH = DATA_DIR / "COEBiddingResultsPrices.csv"
QUOTA_MONTHLY_CSV_PATH = DATA_DIR / "MotorVehicleQuotaQuotaPremiumAndPrevailingQuotaPremiumMonthly.csv"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# 2. Data loading helpers
# ---------------------------------------------------------------------

def load_coe_bidding_results(path: Path) -> pd.DataFrame:
    """
    Load COE Bidding Results / Prices dataset and perform basic cleaning.

    Expected columns (case-insensitive):
        month, bidding_no, vehicle_class, quota,
        bids_success, bids_received, premium
    """
    df = pd.read_csv(path)

    # normalise column names to lower snake case
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # rename to consistent names if needed
    rename_map = {
        "month_(yyyy-mm)": "month",
    }
    df = df.rename(columns=rename_map)

    required_cols = [
        "month",
        "bidding_no",
        "vehicle_class",
        "quota",
        "bids_success",
        "bids_received",
        "premium",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns in COE CSV: {missing}")

    # parse month (YYYY-MM) to datetime -> first day of month
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")

    # numeric conversions
    for col in ["quota", "bids_success", "bids_received", "premium"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # filter out missing / non-positive premiums or quotas
    df = df[(df["premium"] > 0) & (df["quota"] > 0)]

    # keep only Category A & B
    df = df[df["vehicle_class"].isin(["Category A", "Category B"])].copy()

    # basic categorical cleanup
    df["category"] = df["vehicle_class"].map({"Category A": "A", "Category B": "B"})

    # sort by time / bidding round
    df = df.sort_values(["vehicle_class", "month", "bidding_no"]).reset_index(drop=True)

    return df


def load_monthly_quota_table(path: Path) -> pd.DataFrame:
    """
    Load Singstat monthly quota / premium table and reshape to long format.

    The CSV is wide: columns are "DataSeries", "2002Feb", "2002Mar", ...
    We:
        - auto-detect the DataSeries column
        - melt to long (one row per (data_series, month))
        - parse month codes like "2015Jan" to a datetime
    """
    df = pd.read_csv(path)

    # Identify the "data series" column programmatically
    candidates = [c for c in df.columns if "dataseries" in c.lower() or "data series" in c.lower()]
    if not candidates:
        raise ValueError("Could not find DataSeries column in monthly quota CSV.")
    data_series_col = candidates[0]

    # All other columns are month columns
    month_cols = [c for c in df.columns if c != data_series_col]

    # Melt to long
    long_df = df.melt(
        id_vars=data_series_col,
        value_vars=month_cols,
        var_name="month_code",
        value_name="value",
    )

    # Drop missing values
    long_df = long_df.dropna(subset=["value"])

    # Parse month_code like "2015Jan" into datetime
    def parse_month_code(code: str) -> pd.Timestamp:
        code = str(code)
        # Some exports might have space (e.g. "2015 Jan")
        code = code.replace(" ", "")
        year_str = code[:4]
        mon_str = code[4:]
        month_map = {
            "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
            "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
            "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
        }
        # Robustness: handle things like "2015Jan." or lowercase
        mon_str_clean = "".join([ch for ch in mon_str if ch.isalpha()]).title()
        if mon_str_clean not in month_map:
            raise ValueError(f"Unexpected month code format: {code}")
        year = int(year_str)
        month = month_map[mon_str_clean]
        return pd.Timestamp(year=year, month=month, day=1)

    long_df["month"] = long_df["month_code"].apply(parse_month_code)

    # Standardise column name
    long_df = long_df.rename(columns={data_series_col: "data_series"})

    return long_df


def extract_category_monthly_quota(long_df: pd.DataFrame) -> pd.DataFrame:
    """
    From the long Singstat table, extract Category A & B monthly quotas.

    We rely on substring patterns in `data_series` descriptions:
    - Category A: "Cars Up To 1600cc" + "Quota,"
    - Category B: "Cars More Than 1600cc" + "Quota,"
    """
    mask_cat_a = long_df["data_series"].str.contains("Cars Up To 1600cc", case=False, na=False) \
                 & long_df["data_series"].str.contains("Quota", case=False, na=False)
    mask_cat_b = long_df["data_series"].str.contains("Cars More Than 1600cc", case=False, na=False) \
                 & long_df["data_series"].str.contains("Quota", case=False, na=False)

    cat_a = long_df[mask_cat_a].copy()
    cat_b = long_df[mask_cat_b].copy()

    # In case there are multiple quota series (e.g. 1st & 2nd bidding), aggregate
    cat_a_monthly = (
        cat_a.groupby("month")["value"]
        .sum()
        .rename("monthly_quota_A")
        .reset_index()
    )
    cat_b_monthly = (
        cat_b.groupby("month")["value"]
        .sum()
        .rename("monthly_quota_B")
        .reset_index()
    )

    quota_monthly = pd.merge(cat_a_monthly, cat_b_monthly, on="month", how="outer")
    quota_monthly = quota_monthly.sort_values("month").reset_index(drop=True)

    return quota_monthly


# ---------------------------------------------------------------------
# 3. Feature engineering & EDA
# ---------------------------------------------------------------------

def add_features(coe_df: pd.DataFrame, quota_monthly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived features & join monthly quota context.
    """
    df = coe_df.copy()

    # Join monthly quota by category
    quota_monthly_df = quota_monthly_df.copy()
    quota_monthly_df["month"] = pd.to_datetime(quota_monthly_df["month"])

    df = df.merge(
        quota_monthly_df,
        on="month",
        how="left",
    )

    # Map category-specific monthly quota column
    df["monthly_quota_cat"] = np.where(
        df["category"] == "A",
        df["monthly_quota_A"],
        df["monthly_quota_B"],
    )

    # Time features
    df["year"] = df["month"].dt.year
    df["month_num"] = df["month"].dt.month
    df["quarter"] = df["month"].dt.to_period("Q").dt.start_time
    # simple numeric trend (years since first observation)
    df = df.sort_values(["vehicle_class", "month", "bidding_no"])
    df["time_index"] = (
        df["month"].rank(method="dense").astype(int)
    )  # shared time index across categories
    df["trend_years"] = (df["time_index"] - df["time_index"].min()) / 24.0  # ~24 bids per year

    # Logs (guard against zeros)
    df["log_premium"] = np.log(df["premium"])
    df["log_quota"] = np.log(df["quota"])
    df["log_bids_received"] = np.log(df["bids_received"].replace(0, np.nan)).replace(-np.inf, np.nan)
    df["log_bids_received"] = df["log_bids_received"].fillna(df["log_bids_received"].median())

    # lagged premium per category
    df["premium_lag1"] = (
        df.sort_values(["vehicle_class", "month", "bidding_no"])
        .groupby("vehicle_class")["premium"]
        .shift(1)
    )
    df["premium_lag1"] = df["premium_lag1"].fillna(df["premium_lag1"].median())

    # category encoding
    df["is_cat_A"] = (df["category"] == "A").astype(int)

    return df


def plot_eda(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Basic EDA plots:
    - Time series of quota vs premium by category (Figure 1)
    - Scatter log_quota vs log_premium by category
    """
    for cat in ["A", "B"]:
        sub = df[df["category"] == cat].copy()

        fig, ax1 = plt.subplots(figsize=(10, 5))
        ax1.set_title(f"Figure 1.{cat}: COE Premium vs Quota over Time (Category {cat})")
        ax1.plot(sub["month"], sub["premium"], label="Premium")
        ax1.set_ylabel("Premium ($)")
        ax2 = ax1.twinx()
        ax2.bar(sub["month"], sub["quota"], alpha=0.3, width=20, label="Quota")
        ax2.set_ylabel("Quota (Certificates)")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig1_timeseries_cat{cat}.png", dpi=150)
        plt.close(fig)

        # Scatter log-log
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(sub["log_quota"], sub["log_premium"], alpha=0.4)
        ax.set_title(f"Figure 2.{cat}: log(Premium) vs log(Quota) (Category {cat})")
        ax.set_xlabel("log(Quota)")
        ax.set_ylabel("log(Premium)")
        fig.tight_layout()
        fig.savefig(out_dir / f"fig2_loglog_cat{cat}.png", dpi=150)
        plt.close(fig)


# ---------------------------------------------------------------------
# 4. Predictive model: Random Forest
# ---------------------------------------------------------------------

def train_predictive_model(df: pd.DataFrame) -> Tuple[RandomForestRegressor, pd.DataFrame, pd.DataFrame]:
    """
    Train a RandomForestRegressor to predict `premium`.
    Returns model, train_df, test_df (with predictions columns added).
    """
    df_model = df.dropna(subset=["premium", "quota", "bids_received"]).copy()

    # time-ordered split: 80% train, 20% test
    df_model = df_model.sort_values("month").reset_index(drop=True)
    split_idx = int(len(df_model) * 0.8)
    train_df = df_model.iloc[:split_idx].copy()
    test_df = df_model.iloc[split_idx:].copy()

    feature_cols = [
        "quota",
        "bids_received",
        "bids_success",
        "monthly_quota_cat",
        "bidding_no",
        "year",
        "month_num",
        "premium_lag1",
        "is_cat_A",
    ]

    X_train = train_df[feature_cols].values
    y_train = train_df["premium"].values

    X_test = test_df[feature_cols].values
    y_test = test_df["premium"].values

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # predictions
    train_df["pred_premium"] = model.predict(X_train)
    test_df["pred_premium"] = model.predict(X_test)

    # evaluation
    def evaluate(actual, pred, label: str) -> None:
        rmse = math.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        mape = np.mean(np.abs((actual - pred) / actual)) * 100
        print(f"[{label}] RMSE = {rmse:,.0f}, MAE = {mae:,.0f}, MAPE = {mape:,.2f}%")

    print("=== Predictive model performance (premium level) ===")
    evaluate(train_df["premium"], train_df["pred_premium"], "Train")
    evaluate(test_df["premium"], test_df["pred_premium"], "Test")

    return model, train_df, test_df


# ---------------------------------------------------------------------
# 5. Elasticity estimation (log-log linear regression)
# ---------------------------------------------------------------------

def fit_elasticity_models(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Fit log-log linear regressions per category:
        log_premium ~ log_quota + log_bids_received + trend_years

    Returns:
        {
          "A": {"beta_quota": ..., "beta_demand": ..., "r2": ...},
          "B": {...}
        }
    """
    results: Dict[str, Dict[str, float]] = {}

    for cat in ["A", "B"]:
        sub = df[df["category"] == cat].copy()
        sub = sub.dropna(subset=["log_premium", "log_quota", "log_bids_received", "trend_years"])

        X = sub[["log_quota", "log_bids_received", "trend_years"]].values
        y = sub["log_premium"].values

        model = LinearRegression()
        model.fit(X, y)

        r2 = model.score(X, y)
        beta_quota = float(model.coef_[0])
        beta_demand = float(model.coef_[1])

        results[cat] = {
            "beta_quota": beta_quota,
            "beta_demand": beta_demand,
            "r2": r2,
        }

        print(f"=== Elasticity model (Category {cat}) ===")
        print("log(Premium) = a"
              f" + {beta_quota:.3f} * log(Quota)"
              f" + {beta_demand:.3f} * log(BidsReceived)"
              " + ...")
        print(f"R^2 = {r2:.3f}")
        print(f"-> Elasticity of price wrt quota (Category {cat}) ≈ {beta_quota:.3f}")
        print()

    return results


def simulate_price_change_for_delta_quota(
    df: pd.DataFrame,
    elasticity_results: Dict[str, Dict[str, float]],
    category: str,
    delta_quota: float,
    lookback_years: int = 2,
) -> None:
    """
    Using estimated elasticity and typical recent (P, Q), simulate the impact
    of adding delta_quota certificates in a single bidding exercise.

    Prints human-readable explanation.
    """
    category = category.upper()
    if category not in ["A", "B"]:
        raise ValueError("category must be 'A' or 'B'")

    beta = elasticity_results[category]["beta_quota"]

    df_cat = df[df["category"] == category].copy()
    max_month = df_cat["month"].max()
    cutoff_month = max_month - pd.DateOffset(years=lookback_years)

    recent = df_cat[df_cat["month"] >= cutoff_month]
    if recent.empty:
        recent = df_cat

    # typical recent P & Q: median
    P = recent["premium"].median()
    Q = recent["quota"].median()

    Q_new = Q + delta_quota
    if Q_new <= 0:
        raise ValueError("Resulting quota must be positive.")

    # approximate new price via elasticity
    price_ratio = (Q_new / Q) ** beta
    P_new = P * price_ratio

    pct_change = (P_new - P) / P * 100

    print(f"=== Simulation: Category {category}, ΔQuota = {delta_quota:.0f} certificates ===")
    print(f"Assumed typical recent premium: {P:,.0f}, quota: {Q:,.0f}")
    print(f"Estimated elasticity β (price wrt quota) = {beta:.3f}")
    print(f"Implied new premium ≈ {P_new:,.0f} ({pct_change:+.2f}% change vs baseline)")
    print()


# ---------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------

def main():
    # 1) Load datasets
    print("Loading COE bidding results...")
    coe_df = load_coe_bidding_results(COE_CSV_PATH)

    print("Loading monthly quota table (Singstat)...")
    quota_long = load_monthly_quota_table(QUOTA_MONTHLY_CSV_PATH)
    quota_monthly = extract_category_monthly_quota(quota_long)

    # 2) Add features & join
    print("Engineering features...")
    df = add_features(coe_df, quota_monthly)

    # 3) EDA plots
    print("Generating EDA plots in 'outputs/'...")
    plot_eda(df, OUTPUT_DIR)

    # 4) Train predictive model
    print("Training predictive model (Random Forest)...")
    rf_model, train_df, test_df = train_predictive_model(df)

    # Save predictions for inspection
    train_df.to_csv(OUTPUT_DIR / "train_predictions.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # 5) Elasticity estimation
    print("Fitting elasticity models...")
    elasticity_results = fit_elasticity_models(df)

    # 6) Example simulations
    print("Running example simulations of quota changes...")
    simulate_price_change_for_delta_quota(
        df, elasticity_results, category="A", delta_quota=100
    )
    simulate_price_change_for_delta_quota(
        df, elasticity_results, category="B", delta_quota=100
    )

    print("All done. Check the 'outputs/' folder for figures & prediction CSVs.")


if __name__ == "__main__":
    main()
