"""
March Madness prediction utilities using BartTorvik 2026 team results.
- Data mapping: 25 columns, no-header CSV.
- predict_matchup(team1, team2): Barthag-based win probability + 3% Upset Boost.
- Giant Killers: filter teams meeting Upset Alert criteria.
"""
import pandas as pd
from pathlib import Path

# Step 1: Column mapping (exact order when CSV has no header)
TEAM_RESULTS_COLUMNS = [
    "Team", "Conf", "Barthag", "AdjO", "AdjO_Rk", "AdjD", "AdjD_Rk",
    "AdjT", "AdjT_Rk", "WAB", "WAB_Rk", "EFG_O", "EFG_D", "TO_O", "TO_D",
    "ORB", "DRB", "FTR", "FTR_D", "2P_O", "2P_D", "3P_O", "3P_D", "3PR", "3PR_D",
]

DATA_PATH = Path(__file__).resolve().parent / "2026_team_results.csv"


# Optional: map BartTorvik header names (45-col file) to our 25-col schema where they exist
HEADER_TO_SCHEMA = {
    "team": "Team", "conf": "Conf", "barthag": "Barthag",
    "adjoe": "AdjO", "oe rank": "AdjO_Rk", "adjde": "AdjD", "de rank": "AdjD_Rk",
    "adjt": "AdjT", "wab": "WAB", "wab rk": "WAB_Rk", "fun rk": "AdjT_Rk",
}


def load_team_data(
    path: str | Path = DATA_PATH,
    skip_header: bool = False,
    use_header_if_present: bool = True,
) -> pd.DataFrame:
    """
    Load 2026 team results CSV with the prescribed column mapping.
    - No-header file: 25 columns in order [Team, Conf, Barthag, ...]. Set skip_header=True if row 0 is a header to skip.
    - Header file: if use_header_if_present=True and the CSV has a header row, map known columns (team, conf, barthag, adjoe, adjde, etc.) into the 25-column schema; missing columns (e.g. EFG_O, 3P_O) stay NaN.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Peek first row to detect header
    with open(path, encoding="utf-8", errors="replace") as f:
        first = f.readline().strip().lower()

    has_header = use_header_if_present and any(
        x in first for x in ("team", "rank", "adjoe", "barthag")
    )

    if has_header:
        df_raw = pd.read_csv(path)
        cols_lower = {c.strip().lower(): c for c in df_raw.columns}
        df = pd.DataFrame()
        for our_col in TEAM_RESULTS_COLUMNS:
            key = our_col.lower().replace(" ", "_")
            if key in cols_lower:
                df[our_col] = df_raw[cols_lower[key]]
            else:
                for h, s in HEADER_TO_SCHEMA.items():
                    if s == our_col and h in cols_lower:
                        df[our_col] = df_raw[cols_lower[h]]
                        break
                if our_col not in df.columns:
                    df[our_col] = pd.NA
        df = df.reindex(columns=TEAM_RESULTS_COLUMNS)
    else:
        if skip_header:
            df = pd.read_csv(path, skiprows=1, header=None)
        else:
            df = pd.read_csv(path, header=None)
        if len(df.columns) > 25:
            df = df.iloc[:, :25]
        df.columns = TEAM_RESULTS_COLUMNS[: len(df.columns)]

    # Coerce numeric columns (skip Team, Conf)
    numeric_cols = [c for c in TEAM_RESULTS_COLUMNS if c not in ("Team", "Conf")]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def predict_matchup(team1: str, team2: str, df: pd.DataFrame) -> float:
    """
    Win probability for team1 vs team2.
    - Primary weight: Barthag difference (higher Barthag = more likely to win).
    - Style modifier (Upset Boost): if team1 has high 3PR and team2 has poor 3P_D, add 3% to team1's probability.
    Returns float in [0, 1] (probability that team1 wins).
    """
    t1 = df[df["Team"].astype(str).str.strip().str.lower() == team1.strip().lower()]
    t2 = df[df["Team"].astype(str).str.strip().str.lower() == team2.strip().lower()]
    if t1.empty or t2.empty:
        return 0.5  # unknown team(s)
    row1 = t1.iloc[0]
    row2 = t2.iloc[0]
    b1 = float(row1["Barthag"])
    b2 = float(row2["Barthag"])
    # Base probability from Barthag difference (scale so ~0.1 diff ≈ 10% prob swing)
    scale = 2.5
    base_p = 0.5 + scale * (b1 - b2)
    base_p = max(0.02, min(0.98, base_p))

    # Upset Boost: team1 high 3PR and team2 poor 3P_D -> +3% for team1
    try:
        three_pr_1 = float(row1["3PR"]) if pd.notna(row1.get("3PR")) else 0
        three_p_d_2 = float(row2["3P_D"]) if pd.notna(row2.get("3P_D")) else 0
    except Exception:
        three_pr_1, three_p_d_2 = 0, 0
    # 3PR in data may be decimal (0.4) or percent (40); treat > 0.37 or > 37 as high
    high_3pr = (three_pr_1 > 0.37) if three_pr_1 <= 1.0 else (three_pr_1 > 37)
    # Poor 3P_D = allows high 3P%; use median split if we have full df, else threshold (e.g. 3P_D > 35% or 0.35)
    if "3P_D" in df.columns and df["3P_D"].notna().any():
        median_3p_d = df["3P_D"].median()
        poor_3p_d = (three_p_d_2 >= median_3p_d) if median_3p_d == median_3p_d else (three_p_d_2 > 35 if three_p_d_2 > 1 else three_p_d_2 > 0.35)
    else:
        poor_3p_d = three_p_d_2 > 35 if three_p_d_2 > 1 else three_p_d_2 > 0.35
    if high_3pr and poor_3p_d:
        base_p += 0.03
    return max(0.0, min(1.0, base_p))


def filter_giant_killers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Upset Alert: teams that meet all of:
    - AdjO_Rk or AdjD_Rk in Top 25 (rank <= 25; lower is better),
    - 3P_O > 37 (percent or decimal),
    - TO_D in Top 50 (best 50 teams at forcing turnovers; rank by TO_D descending, rank <= 50).
    If 3P_O or TO_D columns are missing, those criteria are skipped (so only rank criteria applied).
    """
    df = df.copy()
    if "AdjO_Rk" not in df.columns and "AdjD_Rk" not in df.columns:
        return pd.DataFrame()
    top25_off_or_def = pd.Series(False, index=df.index)
    if "AdjO_Rk" in df.columns:
        top25_off_or_def = top25_off_or_def | (df["AdjO_Rk"] <= 25)
    if "AdjD_Rk" in df.columns:
        top25_off_or_def = top25_off_or_def | (df["AdjD_Rk"] <= 25)

    if "3P_O" in df.columns and df["3P_O"].notna().any():
        three_p_o = pd.to_numeric(df["3P_O"], errors="coerce")
        high_3p_o = (three_p_o > 0.37) | (three_p_o > 37)
    else:
        high_3p_o = pd.Series(True, index=df.index)

    if "TO_D" in df.columns and df["TO_D"].notna().any():
        to_d = pd.to_numeric(df["TO_D"], errors="coerce")
        to_d_rank = to_d.rank(ascending=False, method="min").astype(int)
        top50_to_d = to_d_rank <= 50
    else:
        top50_to_d = pd.Series(True, index=df.index)

    mask = top25_off_or_def & high_3p_o & top50_to_d
    return df[mask].copy()


def run_giant_killers(path: str | Path = DATA_PATH, skip_header: bool = False) -> pd.DataFrame:
    """Load data and return Giant Killers (Upset Alert) list."""
    df = load_team_data(path, skip_header=skip_header)
    return filter_giant_killers(df)


if __name__ == "__main__":
    import sys
    skip_header = "--skip-header" in sys.argv or "-s" in sys.argv
    path = DATA_PATH
    for a in sys.argv[1:]:
        if a.endswith(".csv") and Path(a).exists():
            path = a
            break

    df = load_team_data(path, skip_header=skip_header)
    print(f"Loaded {len(df)} teams from {path} ({len(df.columns)} columns).")
    print("Columns:", list(df.columns))

    # Giant Killers
    gk = filter_giant_killers(df)
    print(f"\nGiant Killers (Upset Alert): {len(gk)} teams")
    if not gk.empty:
        print(gk[["Team", "Conf", "Barthag", "AdjO_Rk", "AdjD_Rk", "3P_O", "TO_D"]].to_string(index=False))

    # Example matchup if two teams in data
    if len(df) >= 2:
        t1, t2 = df["Team"].iloc[0], df["Team"].iloc[1]
        p = predict_matchup(t1, t2, df)
        print(f"\nExample: P({t1} beats {t2}) = {p:.1%}")
