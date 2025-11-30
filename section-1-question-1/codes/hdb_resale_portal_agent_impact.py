#!/usr/bin/env python3
"""
HDB Resale Portal vs Property Agents – Impact Analysis (revised)

Key metrics:
- total_hdb_resale_transactions: number of resale records from HDB data
- agent_hdb_resale_deals: number of agent-side records from CEA data
- agent_reprs_per_transaction: agent-side records per transaction (0–2+)
- approx_agent_transaction_share: approx. fraction of resale deals that involve at least one agent
  (assuming each deal has at most 2 agents; computed as min(agent_deals / (2 * total_tx), 1.0))

Place the 3 CSVs in a local "data" folder:
  1. CEASalespersonsPropertyTransactionRecordsresidential.csv
  2. ResaleflatpricesbasedonregistrationdatefromJan2017onwards.csv
  3. btomapping.csv
"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# 0. Config
# ---------------------------------------------------------------------

DATA_DIR = Path("data")

CEA_FILE = DATA_DIR / "CEASalespersonsPropertyTransactionRecordsresidential.csv"
HDB_FILE = DATA_DIR / "Resale flat prices based on registration date from Jan-2017 onwards.csv"
BTO_FILE = DATA_DIR / "btomapping.csv"   # optional; used only for context plots

PORTAL_LAUNCH_MONTH = pd.Timestamp("2018-01-01")  # Jan 2018


# ---------------------------------------------------------------------
# 1. Data loading & cleaning
# ---------------------------------------------------------------------

def load_cea(cea_path: Path) -> pd.DataFrame:
    """
    Load CEA Salespersons’ Property Transaction Records, and keep only
    HDB RESALE transactions.

    Important: each row is a *salesperson-side representation* of a deal,
    not a unique property transaction.
    """
    print(f"Loading CEA dataset from {cea_path} ...")
    cea = pd.read_csv(cea_path)

    cea.columns = [c.strip().lower() for c in cea.columns]

    required_cols = {
        "transaction_date",
        "property_type",
        "transaction_type",
        "salesperson_reg_num",
    }
    missing = required_cols - set(cea.columns)
    if missing:
        raise ValueError(f"CEA CSV is missing required columns: {missing}")

    # Filter to HDB resale only
    mask_hdb_resale = (
        (cea["property_type"] == "HDB")
        & (cea["transaction_type"] == "RESALE")
    )
    cea_hdb = cea.loc[mask_hdb_resale].copy()

    # Parse transaction_date like 'JAN-2017' to a month timestamp
    cea_hdb["transaction_month"] = pd.to_datetime(
        cea_hdb["transaction_date"],
        format="%b-%Y",
        errors="coerce",
    )

    before = len(cea_hdb)
    cea_hdb = cea_hdb.dropna(subset=["transaction_month"])
    after = len(cea_hdb)
    if before != after:
        print(f"Dropped {before - after} rows with unparsable transaction_date.")

    return cea_hdb


def load_hdb(hdb_path: Path) -> pd.DataFrame:
    """
    Load HDB Resale flat prices (based on registration date) from Jan-2017 onwards.
    Each row corresponds to one resale transaction (one flat).
    """
    print(f"Loading HDB resale dataset from {hdb_path} ...")
    hdb = pd.read_csv(hdb_path)

    hdb.columns = [c.strip().lower() for c in hdb.columns]
    if "month" not in hdb.columns:
        raise ValueError("HDB CSV is expected to have a 'month' column.")

    hdb["month"] = pd.to_datetime(hdb["month"], format="%Y-%m", errors="coerce")
    hdb = hdb.dropna(subset=["month"])

    return hdb


def load_bto(bto_path: Path) -> pd.DataFrame:
    """
    Load BTO mapping file and infer completion year & units columns.

    You may need to tweak column name heuristics if your file differs.
    """
    print(f"Loading BTO mapping dataset from {bto_path} ...")
    bto = pd.read_csv(bto_path)

    bto.columns = [c.strip().lower() for c in bto.columns]
    print("BTO columns:", bto.columns.tolist())

    completion_cols = [c for c in bto.columns if "complete" in c or "year" in c]
    units_cols = [c for c in bto.columns if "unit" in c or "no_of_units" in c]

    if not completion_cols or not units_cols:
        print(
            "WARNING: Couldn't auto-detect completion year / units columns "
            "in btomapping.csv. Please adjust load_bto()."
        )
        return bto

    bto["completion_year"] = bto[completion_cols[0]].astype(int)
    bto["units"] = bto[units_cols[0]].astype(int)

    return bto


# ---------------------------------------------------------------------
# 2. Feature engineering & metrics
# ---------------------------------------------------------------------

def compute_monthly_cea_metrics(cea_hdb: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate CEA HDB RESALE data to monthly metrics:
      - agent_hdb_resale_deals: count of agent-side records
      - active_agents: number of distinct salesperson_reg_num
    """
    group = cea_hdb.groupby("transaction_month")
    monthly = group.agg(
        agent_hdb_resale_deals=("salesperson_reg_num", "count"),
        active_agents=("salesperson_reg_num", "nunique"),
    ).sort_index()

    return monthly


def compute_monthly_hdb_metrics(hdb: pd.DataFrame) -> pd.DataFrame:
    """
    Compute:
      - total_hdb_resale_transactions: number of HDB resale records per month
    """
    monthly = (
        hdb.groupby("month")
        .size()
        .rename("total_hdb_resale_transactions")
        .to_frame()
        .sort_index()
    )
    return monthly


def join_metrics(
    cea_monthly: pd.DataFrame, hdb_monthly: pd.DataFrame
) -> pd.DataFrame:
    """
    Join CEA & HDB monthly metrics on month, and compute:

      - agent_reprs_per_transaction:
          agent_hdb_resale_deals / total_hdb_resale_transactions
        (interpreted as *agent representations per resale*
         – can be > 1 since each transaction can have seller & buyer agents)

      - approx_agent_transaction_share:
          min(agent_hdb_resale_deals / (2 * total_hdb_resale_transactions), 1.0)
        (interpreted as an approximate share of resale transactions that
         involve at least one agent, assuming max 2 agents per deal)

      - deals_per_active_agent:
          agent_hdb_resale_deals / active_agents
    """
    monthly = (
        hdb_monthly.join(
            cea_monthly.rename_axis("month").reset_index().set_index("month"),
            how="left",
        )
        .sort_index()
    )

    # Fill NaNs where no agent data yet
    monthly[["agent_hdb_resale_deals", "active_agents"]] = monthly[
        ["agent_hdb_resale_deals", "active_agents"]
    ].fillna(0)

    tx = monthly["total_hdb_resale_transactions"].replace(0, np.nan)

    # Agent representations per transaction (0–2+)
    monthly["agent_reprs_per_transaction"] = (
        monthly["agent_hdb_resale_deals"] / tx
    )

    # Approximate share of transactions with at least one agent (0–1)
    monthly["approx_agent_transaction_share"] = (
        monthly["agent_hdb_resale_deals"] / (2.0 * tx)
    ).clip(upper=1.0)

    # Productivity: deals per active agent
    monthly["deals_per_active_agent"] = (
        monthly["agent_hdb_resale_deals"]
        / monthly["active_agents"].replace(0, np.nan)
    )

    # Optional: mask months with extremely low HDB volume
    low_vol_mask = monthly["total_hdb_resale_transactions"] < 50
    if low_vol_mask.any():
        print(
            f"Masking {low_vol_mask.sum()} low-volume months "
            "in ratio metrics (total_hdb_resale_transactions < 50)."
        )
        ratio_cols = [
            "agent_reprs_per_transaction",
            "approx_agent_transaction_share",
        ]
        monthly.loc[low_vol_mask, ratio_cols] = np.nan

    return monthly


def summarise_pre_post(
    monthly: pd.DataFrame, cutoff: pd.Timestamp
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simple summary statistics pre vs post portal launch.
    """
    pre = monthly.loc[monthly.index < cutoff].copy()
    post = monthly.loc[monthly.index >= cutoff].copy()

    def summary(df: pd.DataFrame) -> pd.DataFrame:
        cols = [
            "total_hdb_resale_transactions",
            "agent_hdb_resale_deals",
            "agent_reprs_per_transaction",
            "approx_agent_transaction_share",
            "active_agents",
            "deals_per_active_agent",
        ]
        existing = [c for c in cols if c in df.columns]
        return df[existing].mean().to_frame("monthly_mean").T

    return summary(pre), summary(post)


def compute_bto_by_year(bto: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate BTO units by completion year for context.
    """
    if "completion_year" not in bto.columns or "units" not in bto.columns:
        raise ValueError(
            "BTO dataframe must have 'completion_year' and 'units' columns. "
            "Check load_bto()."
        )

    by_year = (
        bto.groupby("completion_year")["units"]
        .sum()
        .rename("bto_units")
        .to_frame()
        .sort_index()
    )
    return by_year


# ---------------------------------------------------------------------
# 3. Plotting
# ---------------------------------------------------------------------

def plot_time_series(monthly: pd.DataFrame) -> None:
    """
    Create basic time-series charts for:
      - total transactions vs agent-side representations
      - approximate agent usage share & productivity
    """

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1, ax2 = axes

    # Top panel: total transactions vs agent-side representations
    ax1.plot(
        monthly.index,
        monthly["total_hdb_resale_transactions"],
        label="Total HDB resale transactions (HDB)",
    )
    ax1.plot(
        monthly.index,
        monthly["agent_hdb_resale_deals"],
        label="Agent-side HDB resale representations (CEA)",
    )
    ax1.axvline(PORTAL_LAUNCH_MONTH, linestyle="--", linewidth=1)
    ax1.text(
        PORTAL_LAUNCH_MONTH,
        ax1.get_ylim()[1] * 0.95,
        "Portal launch\n(Jan 2018)",
        ha="left",
        va="top",
    )
    ax1.set_ylabel("Count")
    ax1.set_title("Monthly HDB resale volume vs agent representations")
    ax1.legend()

    # Bottom panel: approximate agent usage share & productivity
    ax2.plot(
        monthly.index,
        monthly["approx_agent_transaction_share"],
        label="Approx. share of resale transactions with agent (0–1)",
    )
    ax2.plot(
        monthly.index,
        monthly["deals_per_active_agent"],
        label="Deals per active agent (CEA)",
    )
    ax2.axvline(PORTAL_LAUNCH_MONTH, linestyle="--", linewidth=1)
    ax2.set_ylabel("Ratio / count")
    ax2.set_title("Agent usage & productivity over time")
    ax2.legend()

    fig.autofmt_xdate()
    fig.tight_layout()


def plot_bto_context(
    bto_by_year: pd.DataFrame, monthly: pd.DataFrame
) -> None:
    # Annualise HDB resale counts
    hdb_annual = (
        monthly["total_hdb_resale_transactions"]
        .groupby(monthly.index.year)
        .sum()
        .rename("hdb_resale_transactions")
        .to_frame()
    )

    combined = hdb_annual.join(bto_by_year, how="outer").sort_index()

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # HDB resale transactions – blue
    ax1.bar(
        combined.index - 0.2,
        combined["hdb_resale_transactions"],
        width=0.4,
        label="Annual HDB resale transactions",
        color="tab:blue",
    )
    ax1.set_ylabel("HDB resale transactions")

    # BTO units – orange, on twin axis
    ax2 = ax1.twinx()
    ax2.bar(
        combined.index + 0.2,
        combined["bto_units"],
        width=0.4,
        label="BTO units completing",
        color="tab:orange",
    )
    ax2.set_ylabel("BTO units (estimated)")

    ax1.set_title("HDB resale volume vs BTO completions (context)")
    ax1.set_xlabel("Year")

    # Combined legend
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc="upper left")

    fig.tight_layout()



# ---------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------

def main() -> None:
    # Load datasets
    cea_hdb = load_cea(CEA_FILE)
    hdb = load_hdb(HDB_FILE)

    # Compute monthly metrics
    cea_monthly = compute_monthly_cea_metrics(cea_hdb)
    hdb_monthly = compute_monthly_hdb_metrics(hdb)
    monthly = join_metrics(cea_monthly, hdb_monthly)

    # Pre/post summary
    pre_summary, post_summary = summarise_pre_post(monthly, PORTAL_LAUNCH_MONTH)
    print("\n=== Monthly averages BEFORE portal launch (pre-2018) ===")
    print(pre_summary.round(3))
    print("\n=== Monthly averages AFTER portal launch (2018 onwards) ===")
    print(post_summary.round(3))

    # Save metrics
    out_file = DATA_DIR / "hdb_resale_agent_metrics_monthly.csv"
    monthly.to_csv(out_file, index_label="month")
    print(f"\nSaved monthly metrics to {out_file}")

    # Plots
    plot_time_series(monthly)

    if BTO_FILE.exists():
        try:
            bto = load_bto(BTO_FILE)
            if "completion_year" in bto.columns and "units" in bto.columns:
                bto_by_year = compute_bto_by_year(bto)
                plot_bto_context(bto_by_year, monthly)
            else:
                print(
                    "Skipping BTO context plot – missing completion_year/units "
                    "columns after load_bto()."
                )
        except Exception as e:
            print(f"Failed to build BTO context plot: {e}")

    plt.show()


if __name__ == "__main__":
    main()
