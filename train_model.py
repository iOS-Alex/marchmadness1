"""
Train a Logistic Regression model for NCAA champion prediction.
Uses AdjEM, EFG_O, EFG_D, WAB; StandardScaler; and Elite Efficiency heuristic.
"""
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split  # optional, for validation

FEATURE_COLS = ["AdjEM", "EFG_O", "EFG_D", "WAB"]
TARGET_COL = "is_champion"
MODEL_PATH = "march_madness.model"
SCALER_PATH = "scaler.joblib"

# Time-based weighting: current season = 1.0, each prior year -0.1, floor 0.1
CURRENT_SEASON = 2026
WEIGHT_DECAY = 0.1
WEIGHT_FLOOR = 0.1


def load_data(path: str = "ncaa_data.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in FEATURE_COLS + ["AdjOE", "AdjDE", "Season"]:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in {path}. Run get_data.py first.")
    df = df.dropna(subset=FEATURE_COLS + ["AdjOE", "AdjDE", "Season"])
    return df


def get_top25_thresholds_by_season(df: pd.DataFrame) -> dict:
    """
    For each season, get the 25th-best AdjOE (25th largest) and 25th-best AdjDE (25th smallest).
    Used by the Elite Efficiency heuristic.
    """
    thresholds = {}
    for season, g in df.groupby("Season"):
        adjoe_25 = g["AdjOE"].nlargest(25).iloc[-1] if len(g) >= 25 else g["AdjOE"].min()
        adjde_25 = g["AdjDE"].nsmallest(25).iloc[-1] if len(g) >= 25 else g["AdjDE"].max()
        thresholds[int(season)] = {"adjoe_25": float(adjoe_25), "adjde_25": float(adjde_25)}
    return thresholds


def champion_probability_with_heuristic(
    prob: float, adjoe: float, adjde: float, season: int, thresholds: dict
) -> float:
    """
    If AdjOE and AdjDE are not both in the top 25 for that season, reduce probability by 50%.
    """
    t = thresholds.get(season)
    if t is None:
        return prob
    in_top25_oe = adjoe >= t["adjoe_25"]
    in_top25_de = adjde <= t["adjde_25"]  # lower AdjDE is better
    if in_top25_oe and in_top25_de:
        return prob
    return prob * 0.5


def time_based_weights(season_series: pd.Series) -> pd.Series:
    """Weight = 1.0 for current season, decrease by 0.1 per year prior, floor 0.1."""
    years_back = CURRENT_SEASON - season_series.astype(int)
    raw = 1.0 - WEIGHT_DECAY * years_back
    return raw.clip(lower=WEIGHT_FLOOR)


def main():
    df = load_data()
    X = df[FEATURE_COLS].astype(float)
    y = df[TARGET_COL]

    # Time-based weighting: 2026=1.0, 2025=0.9, 2024=0.8, ... floor 0.1
    df["weight"] = time_based_weights(df["Season"])
    sample_weight = df["weight"].values
    print(f"Time-based weights: min={sample_weight.min():.2f}, max={sample_weight.max():.2f} (by season)")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, y, sample_weight=sample_weight)

    # Per-season top-25 thresholds for heuristic
    thresholds = get_top25_thresholds_by_season(df)

    # Validation: print coefficients
    print("Model coefficients (scaled features):")
    for name, coef in zip(FEATURE_COLS, model.coef_[0]):
        print(f"  {name}: {coef:.4f}")
    print(f"  Intercept: {model.intercept_[0]:.4f}")

    # Save model (+ thresholds for heuristic) and scaler
    joblib.dump(
        {"model": model, "feature_cols": FEATURE_COLS, "top25_thresholds": thresholds},
        MODEL_PATH,
    )
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved model to {MODEL_PATH}, scaler to {SCALER_PATH}")


if __name__ == "__main__":
    main()
