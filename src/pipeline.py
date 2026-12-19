"""
Reproducible ETL & Statistical Audit Pipeline (v2.0)
Empirical Audit of Distance Inflation and Incentive Decay in Gig-Economy Delivery
Location: Bogota, Colombia | Period: 2025-12-05 to 2026-01-31 (N = 26 shifts)

Usage:
    python src/pipeline.py
"""

from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "didi_shifts_26.csv"
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "didi_audited.csv"
DB_PATH = BASE_DIR / "data" / "processed" / "didi_audit.db"

REQUIRED_COLUMNS = {
    "shift_date",
    "start_time",
    "end_time",
    "km_google_maps",
    "km_didi_app",
    "gross_guaranteed_cop",
    "base_earnings_cop",
    "bonus_supplement_cop",
    "physical_orders",
    "progress_units",
    "operating_expenses_cop",
}


def time_to_minutes(hhmm: str) -> int:
    """Convert HH:MM string to minutes from midnight."""
    parts = str(hhmm).strip().zfill(5).split(":")
    return int(parts[0]) * 60 + int(parts[1])


def compute_shift_hours(start_time: str, end_time: str) -> float:
    """Compute shift duration in hours, handling midnight rollover."""
    t_start = time_to_minutes(start_time)
    t_end = time_to_minutes(end_time)
    if t_end < t_start:
        t_end += 24 * 60
    return round((t_end - t_start) / 60.0, 2)


def extract(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    """Load immutable bronze CSV and enforce schema contract."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    df = pd.read_csv(raw_path, dtype={"shift_date": str, "start_time": str, "end_time": str})
    missing = REQUIRED_COLUMNS - set(df.columns)
    assert not missing, f"Schema violation: missing columns {missing}"
    return df


def transform_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    """Clean types, engineer audit metrics, and run strict data-integrity assertions."""
    out = df.copy()
    out["shift_date"] = pd.to_datetime(out["shift_date"], format="%Y-%m-%d")
    out["month"] = out["shift_date"].dt.strftime("%Y-%m")
    out["shift_hours"] = out.apply(
        lambda r: compute_shift_hours(r["start_time"], r["end_time"]), axis=1
    )
    out["shift_type"] = np.where(
        out["start_time"].str.slice(0, 2).astype(int) >= 17,
        "evening_short",
        "full_day",
    )

    # Spatial discrepancy metrics
    out["km_gap"] = (out["km_didi_app"] - out["km_google_maps"]).round(2)
    out["distance_inflation_ratio"] = (
        out["km_didi_app"] / out["km_google_maps"]
    ).round(4)

    # Earnings and incentive decomposition (observed values, zero synthetic ratios)
    out["bonus_share"] = (
        out["bonus_supplement_cop"] / out["gross_guaranteed_cop"]
    ).round(4)
    out["expense_missing_flag"] = (out["operating_expenses_cop"] == 0).astype(int)
    out["net_earnings_cop"] = out["gross_guaranteed_cop"] - out["operating_expenses_cop"]
    out["gross_hourly_cop"] = (out["gross_guaranteed_cop"] / out["shift_hours"]).round(2)
    out["net_hourly_cop"] = np.where(
        out["expense_missing_flag"] == 0,
        (out["net_earnings_cop"] / out["shift_hours"]).round(2),
        np.nan,
    )

    # Order recognition efficiency
    out["bonus_recognition_rate"] = (
        out["progress_units"] / out["physical_orders"]
    ).round(4)
    out["high_inflation_flag"] = (out["distance_inflation_ratio"] >= 2.0).astype(int)

    # Data Integrity Assertions (fail fast before any statistical claim)
    assert out["shift_date"].is_unique, "Duplicate shift_date detected."
    assert (out["shift_hours"] > 0).all() and (out["shift_hours"] <= 16).all(), "Invalid shift duration."
    assert (
        out["base_earnings_cop"] + out["bonus_supplement_cop"] == out["gross_guaranteed_cop"]
    ).all(), "Accounting identity violated: base + bonus != gross."
    assert (out["km_google_maps"] > 0).all() and (out["km_didi_app"] > 0).all(), "Non-positive distance."
    assert (out["progress_units"] <= out["physical_orders"]).all(), "progress_units exceeds physical_orders."
    assert out["bonus_share"].between(0.0, 1.0).all(), "bonus_share out of [0, 1]."

    out["shift_date"] = out["shift_date"].dt.strftime("%Y-%m-%d")
    return out


def run_statistical_audit(df: pd.DataFrame) -> dict:
    """Compute exact descriptive statistics and hypothesis tests dynamically at runtime."""
    dec = df.loc[df["month"] == "2025-12", "bonus_share"]
    jan = df.loc[df["month"] == "2026-01", "bonus_share"]

    t_bonus, p_bonus_t = stats.ttest_ind(dec, jan, equal_var=False)
    u_bonus, p_bonus_u = stats.mannwhitneyu(dec, jan, alternative="two-sided")

    rho_eff, p_eff = stats.spearmanr(
        df["distance_inflation_ratio"], df["bonus_recognition_rate"]
    )

    norm_hr = df.loc[df["high_inflation_flag"] == 0, "gross_hourly_cop"]
    crit_hr = df.loc[df["high_inflation_flag"] == 1, "gross_hourly_cop"]
    t_crit, p_crit_t = stats.ttest_ind(norm_hr, crit_hr, equal_var=False)
    u_crit, p_crit_u = stats.mannwhitneyu(norm_hr, crit_hr, alternative="two-sided")

    ratio_ci = stats.t.interval(
        0.95,
        df=len(df) - 1,
        loc=df["distance_inflation_ratio"].mean(),
        scale=stats.sem(df["distance_inflation_ratio"]),
    )

    slope, intercept, r_val, p_ols, _ = stats.linregress(
        df["physical_orders"], df["gross_guaranteed_cop"]
    )
    residuals = df["gross_guaranteed_cop"] - (slope * df["physical_orders"] + intercept)

    return {
        "n_shifts": len(df),
        "n_dec": len(dec),
        "n_jan": len(jan),
        "total_hours": round(df["shift_hours"].sum(), 2),
        "total_orders": int(df["physical_orders"].sum()),
        "total_progress_units": int(df["progress_units"].sum()),
        "km_google_total": round(df["km_google_maps"].sum(), 2),
        "km_didi_total": round(df["km_didi_app"].sum(), 2),
        "ratio_mean": round(df["distance_inflation_ratio"].mean(), 3),
        "ratio_median": round(df["distance_inflation_ratio"].median(), 3),
        "ratio_ci95": (round(ratio_ci[0], 3), round(ratio_ci[1], 3)),
        "bonus_share_dec": round(dec.mean(), 4),
        "bonus_share_jan": round(jan.mean(), 4),
        "bonus_welch_t": round(t_bonus, 3),
        "bonus_welch_p": round(p_bonus_t, 5),
        "bonus_mw_p": round(p_bonus_u, 5),
        "spearman_rho_eff": round(rho_eff, 3),
        "spearman_p_eff": round(p_eff, 5),
        "gross_hourly_normal": round(norm_hr.mean(), 2),
        "gross_hourly_high_infl": round(crit_hr.mean(), 2),
        "high_infl_n": len(crit_hr),
        "high_infl_welch_p": round(p_crit_t, 5),
        "high_infl_mw_p": round(p_crit_u, 5),
        "ols_beta_order": round(slope, 2),
        "ols_r2": round(r_val**2, 3),
        "ols_sigma_res": round(residuals.std(ddof=1), 2),
        "missing_expense_days": int(df["expense_missing_flag"].sum()),
    }


def export_artifacts(df: pd.DataFrame, processed_path: Path = PROCESSED_PATH, db_path: Path = DB_PATH) -> None:
    """Save clean CSV and local SQLite database for reproducible SQL querying."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)
    with sqlite3.connect(db_path) as conn:
        df.to_sql("didi_shifts_audited", conn, if_exists="replace", index=False)


def print_summary(res: dict) -> None:
    print("=" * 72)
    print("EMPIRICAL AUDIT SUMMARY — GIG-ECONOMY DELIVERY (N = 26 SHIFTS)")
    print("=" * 72)
    print(f"Shifts audited:              {res['n_shifts']} (Dec 2025: {res['n_dec']}, Jan 2026: {res['n_jan']})")
    print(f"Total hours / orders:        {res['total_hours']} h / {res['total_orders']} physical ({res['total_progress_units']} bonus-eligible)")
    print(f"Missing expense days (NaN):  {res['missing_expense_days']} (preserved without imputation)")
    print("-" * 72)
    print(f"App km vs. Google Maps km:   {res['km_didi_total']} km vs. {res['km_google_total']} km")
    print(f"Distance inflation ratio:    mean={res['ratio_mean']}x | median={res['ratio_median']}x | 95% CI={res['ratio_ci95']}")
    print(f"Ratio vs. recognition rate:  Spearman rho={res['spearman_rho_eff']} (p={res['spearman_p_eff']})")
    print("-" * 72)
    print(f"Bonus share (Dec -> Jan):    {res['bonus_share_dec']*100:.1f}% -> {res['bonus_share_jan']*100:.1f}%")
    print(f"Incentive decay test:        Welch t={res['bonus_welch_t']} (p={res['bonus_welch_p']}) | Mann-Whitney p={res['bonus_mw_p']}")
    print(f"Gross hourly (RO<2 vs >=2):  {res['gross_hourly_normal']:,.0f} vs. {res['gross_hourly_high_infl']:,.0f} COP/h (n={res['high_infl_n']}, MW p={res['high_infl_mw_p']})")
    print(f"OLS (orders -> gross COP):   beta={res['ols_beta_order']:,.0f} COP/order | R2={res['ols_r2']} | residual SD={res['ols_sigma_res']:,.0f} COP")
    print("=" * 72)
    print("ALL DATA-INTEGRITY ASSERTIONS PASSED.")


def main() -> None:
    df_raw = extract()
    df_clean = transform_and_validate(df_raw)
    export_artifacts(df_clean)
    results = run_statistical_audit(df_clean)
    print_summary(results)


if __name__ == "__main__":
    main()
