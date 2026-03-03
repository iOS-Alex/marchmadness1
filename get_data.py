"""
Scrape NCAA basketball data from BartTorvik (2015-2025, skip 2020).
Exports combined dataset to ncaa_data.csv.
Feature enrichment: 2026 base (team_results) + Four Factors (eFG%) merged on Team.
"""
import argparse
import os
import requests
import pandas as pd
from io import StringIO
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BASE_URL = "https://barttorvik.com/trank.php?year={year}&sort=&top=0&conlimit=All&csv=1"
URL_2026_TEAM_RESULTS = "https://barttorvik.com/2026_team_results.csv"
URL_2026_FOUR_FACTORS = "https://barttorvik.com/fourfactors.php?year=2026&csv=1"
def _fourfactors_2026_paths():
    """Return paths to try for local Four Factors CSV (e.g. fourfactors_2026.csv or fourfactors_2026.csv.csv)."""
    out = []
    env_path = os.environ.get("FOURFACTORS_2026_PATH")
    if env_path:
        out.append(env_path)
    out.extend([
        str(BASE_DIR / "fourfactors_2026.csv"),
        str(BASE_DIR / "fourfactors_2026.csv.csv"),
    ])
    return out


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://barttorvik.com/",
}
EFG_PLACEHOLDER = 50.0

# Target columns we want in the final dataframe
TARGET_COLS = [
    "Team", "Conf", "AdjOE", "AdjDE", "Barthag", "EFG_O", "EFG_D", "WAB", "Postseason", "Season"
]


def fetch_year(year: int, session: requests.Session) -> pd.DataFrame:
    """Fetch and parse one season's CSV from BartTorvik."""
    url = BASE_URL.format(year=year)
    resp = session.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    text = resp.text.strip()
    if "Verifying" in text or text.startswith("<"):
        raise ValueError(
            "BartTorvik returned a browser verification page instead of CSV. "
            "Run with --demo to generate sample data and test the pipeline, or download CSV manually from the site."
        )
    df = pd.read_csv(StringIO(text))
    return df


# BartTorvik CSV header variants -> our name
COL_ALIASES = {
    "team": "Team",
    "adjoe": "AdjOE", "adj o": "AdjOE", "adjo": "AdjOE",
    "adjde": "AdjDE", "adj d": "AdjDE", "adjd": "AdjDE",
    "conf": "Conf", "conference": "Conf",
    "barthag": "Barthag",
    "efg%": "EFG_O", "efg_o": "EFG_O", "efg o": "EFG_O",
    "efgd%": "EFG_D", "efg_d": "EFG_D", "efg d": "EFG_D",
    "wab": "WAB",
    "postseason": "Postseason",
}


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map source columns to our standard names."""
    result = pd.DataFrame()
    cols_lower = {c.strip().lower(): c for c in df.columns}

    for target in TARGET_COLS:
        if target == "Season":
            continue
        key = target.lower()
        src_col = cols_lower.get(key)
        if src_col is None:
            for alias, name in COL_ALIASES.items():
                if name == target and alias in cols_lower:
                    src_col = cols_lower[alias]
                    break
        if src_col is None:
            raise ValueError(f"Column not found for {target}. Available: {list(df.columns)}")
        result[target] = df[src_col]
    return result


def build_combined(df: pd.DataFrame) -> pd.DataFrame:
    """Add target and AdjEM, coerce numerics."""
    combined = df.copy()
    combined["is_champion"] = (combined["Postseason"].astype(str).str.strip().str.upper() == "CHAMP").astype(int)
    combined["AdjEM"] = combined["AdjOE"].astype(float) - combined["AdjDE"].astype(float)
    for col in ["AdjOE", "AdjDE", "Barthag", "EFG_O", "EFG_D", "WAB"]:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")
    return combined


# ---- 2026 Feature Enrichment: team_results + Four Factors (eFG%) ----

# Team name canonical form for merge (so "N.C. State" matches "NC State", "Iowa St." matches "Iowa State")
TEAM_NORM_ALIASES = {
    "nc state": "nc state", "n c state": "nc state",
    "iowa st": "iowa state", "iowa st.": "iowa state",
    "michigan st": "michigan state", "michigan st.": "michigan state",
    "utah st": "utah state", "utah st.": "utah state",
    "ohio st": "ohio state", "ohio st.": "ohio state",
    "florida st": "florida state", "florida st.": "florida state",
    "kansas st": "kansas state", "kansas st.": "kansas state",
    "oklahoma st": "oklahoma state", "oklahoma st.": "oklahoma state",
    "san diego st": "san diego state", "san diego st.": "san diego state",
    "colorado st": "colorado state", "colorado st.": "colorado state",
    "penn st": "penn state", "penn st.": "penn state",
    "mississippi st": "mississippi state", "mississippi st.": "mississippi state",
    "georgia st": "georgia state", "georgia st.": "georgia state",
    "boise st": "boise state", "boise st.": "boise state",
    "st johns": "st john's", "st. johns": "st john's", "st john's": "st john's", "st. john's": "st john's",
    "saint marys": "saint mary's", "saint mary's": "saint mary's", "st mary's": "saint mary's",
    "saint louis": "saint louis", "st louis": "saint louis",
    "arizona st": "arizona state", "arizona st.": "arizona state",
    "mississippi st": "mississippi state", "mississippi st.": "mississippi state",
    "unlv": "unlv", "lsu": "lsu", "ucf": "ucf", "usc": "usc", "smu": "smu", "tcu": "tcu", "uab": "uab",
}


def _team_canonical(name: str) -> str:
    """Single team name to canonical key for join."""
    s = str(name).strip().strip('"').lower().replace(".", "").strip()
    s = " ".join(s.split())
    return TEAM_NORM_ALIASES.get(s, s)


def _normalize_team(s: pd.Series) -> pd.Series:
    """Normalize team names for join: strip, lowercase, canonical form."""
    return s.astype(str).apply(_team_canonical)

def fetch_2026_team_results(session: requests.Session | None = None) -> pd.DataFrame | None:
    """Fetch 2026 team results CSV (AdjOE, AdjDE, WAB). No eFG columns."""
    sess = session or requests.Session()
    try:
        resp = sess.get(URL_2026_TEAM_RESULTS, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        text = resp.text.strip()
        if "Verifying" in text or text.startswith("<"):
            return None
        df = pd.read_csv(StringIO(text))
    except Exception:
        return None
    cols_lower = {c.strip().lower(): c for c in df.columns}
    out = pd.DataFrame()
    team_col = cols_lower.get("team")
    if team_col is None:
        return None
    out["Team"] = df[team_col].astype(str).str.strip()
    for dst, keys in [("AdjOE", ["adjoe"]), ("AdjDE", ["adjde"]), ("WAB", ["wab"])]:
        col = None
        for k in keys:
            if k in cols_lower:
                col = df[cols_lower[k]]
                break
        if col is None:
            return None
        out[dst] = pd.to_numeric(col, errors="coerce")
    out["AdjEM"] = out["AdjOE"].astype(float) - out["AdjDE"].astype(float)
    out["Season"] = 2026
    return out.dropna(subset=["Team", "AdjOE", "AdjDE"])


def _find_efg_col(df: pd.DataFrame, offense: bool) -> pd.Series | None:
    """Find eFG column in Four Factors CSV. Tries EFG%, EFGD%, off_efg, def_efg, and names containing 'efg'."""
    cols_lower = {c.strip().lower(): c for c in df.columns}
    if offense:
        for key in ("efg%", "efg_o", "efg o", "off_efg", "efgo", "off efg%", "efg% off"):
            if key in cols_lower:
                return pd.to_numeric(df[cols_lower[key]], errors="coerce")
        for c in df.columns:
            cl = c.strip().lower()
            if "efg" in cl and "def" not in cl and "d%" not in cl and cl != "efgd%":
                return pd.to_numeric(df[c], errors="coerce")
    else:
        for key in ("efgd%", "efg%d", "efg_d", "efg d", "def_efg", "efgd", "def efg%", "efg%d def"):
            if key in cols_lower:
                return pd.to_numeric(df[cols_lower[key]], errors="coerce")
        for c in df.columns:
            cl = c.strip().lower()
            if "efg" in cl and ("def" in cl or "d%" in cl or cl == "efgd%"):
                return pd.to_numeric(df[c], errors="coerce")
    return None


def fetch_2026_four_factors(session: requests.Session | None = None) -> pd.DataFrame | None:
    """
    Load Four Factors CSV for 2026 (eFG% offense/defense).
    1. Try local file(s): fourfactors_2026.csv, fourfactors_2026.csv.csv, or FOURFACTORS_2026_PATH.
    2. Fallback: fetch from URL (may be bot-blocked).
    """
    for path in _fourfactors_2026_paths():
        if os.path.isfile(path):
            try:
                df = pd.read_csv(path)
                if not df.empty:
                    parsed = _parse_four_factors_df(df)
                    if parsed is not None:
                        return parsed
            except Exception:
                pass
    # Fallback: fetch from URL
    sess = session or requests.Session()
    try:
        resp = sess.get(URL_2026_FOUR_FACTORS, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        text = resp.text.strip()
        if "Verifying" in text or text.startswith("<"):
            return None
        df = pd.read_csv(StringIO(text))
    except Exception:
        return None
    return _parse_four_factors_df(df) if not df.empty else None


def _parse_four_factors_df(df: pd.DataFrame) -> pd.DataFrame | None:
    cols_lower = {c.strip().lower(): c for c in df.columns}
    team_col = cols_lower.get("team") or cols_lower.get("teamname") or cols_lower.get("name")
    if team_col is None:
        return None
    out = pd.DataFrame()
    out["Team"] = df[team_col].astype(str).str.strip()
    efg_o = _find_efg_col(df, offense=True)
    efg_d = _find_efg_col(df, offense=False)
    if efg_o is not None:
        out["EFG_O"] = efg_o
    if efg_d is not None:
        out["EFG_D"] = efg_d
    if "EFG_O" not in out.columns and "EFG_D" not in out.columns:
        return None
    return out


def merge_2026_enriched(
    base: pd.DataFrame, four_factors: pd.DataFrame | None
) -> pd.DataFrame:
    """
    Left-join base (2026 team results) with Four Factors on Team.
    Fills EFG_O and EFG_D from four_factors where matched; only uses EFG_PLACEHOLDER when merge fails (no match or no four_factors).
    """
    result = base.copy()
    if four_factors is None or four_factors.empty:
        result["EFG_O"] = EFG_PLACEHOLDER
        result["EFG_D"] = EFG_PLACEHOLDER
        return result
    # Normalize team names for join
    base_team = _normalize_team(result["Team"])
    ff_team = _normalize_team(four_factors["Team"])
    # Left join: keep all base rows, add EFG from four_factors where Team matches
    merge_col = "_team_norm"
    result[merge_col] = base_team
    four_factors = four_factors.copy()
    four_factors[merge_col] = ff_team
    ff_cols = ["EFG_O", "EFG_D"] if "EFG_O" in four_factors.columns and "EFG_D" in four_factors.columns else (
        ["EFG_O"] if "EFG_O" in four_factors.columns else ["EFG_D"]
    )
    merged = result[[merge_col]].merge(
        four_factors[[merge_col] + ff_cols].drop_duplicates(subset=[merge_col], keep="first"),
        on=merge_col,
        how="left",
    )
    for col in ff_cols:
        result[col] = merged[col]
    result.drop(columns=[merge_col], inplace=True, errors="ignore")
    # Only use placeholder where merge failed (NaN)
    for col in ["EFG_O", "EFG_D"]:
        if col in result.columns:
            result[col] = result[col].fillna(EFG_PLACEHOLDER)
        else:
            result[col] = EFG_PLACEHOLDER
    return result


def _fallback_efg_from_historical(base: pd.DataFrame) -> pd.DataFrame | None:
    """
    Fallback when Four Factors unavailable: use EFG from ncaa_data.csv (latest season)
    for teams that match by name. Gives real eFG for returning teams.
    """
    hist_path = os.environ.get("DATA_PATH", str(BASE_DIR / "ncaa_data.csv"))
    if not os.path.isfile(hist_path):
        return None
    try:
        hist = pd.read_csv(hist_path)
        for c in ["Team", "EFG_O", "EFG_D", "Season"]:
            if c not in hist.columns:
                return None
        latest = hist[hist["Season"] == hist["Season"].max()].drop_duplicates("Team", keep="first")
        if latest.empty:
            return None
        return latest[["Team", "EFG_O", "EFG_D"]].copy()
    except Exception:
        return None


def get_2026_enriched(session: requests.Session | None = None) -> pd.DataFrame | None:
    """
    Fetch 2026 base (team_results) and Four Factors, left-join on Team.
    Fallback order: 1) Four Factors (local file or URL), 2) Historical ncaa_data eFG, 3) 50.0 placeholder.
    """
    base = fetch_2026_team_results(session)
    if base is None or base.empty or len(base) < 10:
        return None
    four_factors = fetch_2026_four_factors(session)
    if four_factors is None:
        four_factors = _fallback_efg_from_historical(base)
    merged = merge_2026_enriched(base, four_factors)
    merged["is_champion"] = 0
    return merged


# Placeholder names for 2025/26 season dropdown (demo data). Replace with real data from BartTorvik.
DEMO_2026_TEAM_NAMES = [
    "Duke", "North Carolina", "Kansas", "Kentucky", "Gonzaga", "UCLA", "Villanova",
    "Michigan State", "Texas", "Baylor", "Arizona", "Houston", "Purdue", "Connecticut",
    "Marquette", "Tennessee", "Alabama", "Creighton", "Illinois", "Iowa State",
    "Auburn", "Florida", "Virginia", "Miami (FL)", "San Diego State", "Xavier",
    "Ohio State", "Indiana", "Michigan", "Wisconsin", "Maryland", "Rutgers",
    "Seton Hall", "St. John's", "Providence", "Butler", "Georgetown", "Syracuse",
    "Louisville", "Notre Dame", "Florida State", "Virginia Tech", "NC State", "Wake Forest",
    "Clemson", "Georgia Tech", "Boston College", "Pittsburgh",
]


def write_demo_csv(out_path: str = "ncaa_data.csv") -> None:
    """Write a small synthetic dataset so train_model and the API can run when the site blocks."""
    import random
    random.seed(42)
    years = [y for y in range(2015, 2027) if y != 2020]  # include 2026 for 2025/26 dropdown
    rows = []
    for year in years:
        # 2026 (2025/26) uses readable names for dropdown; other years are for stats only
        n_teams = len(DEMO_2026_TEAM_NAMES) if year == 2026 else 350
        for i in range(n_teams):
            team_name = DEMO_2026_TEAM_NAMES[i] if year == 2026 else f"Team_{year}_{i}"
            adj_oe = 95 + random.gammavariate(8, 2.5)
            adj_de = 95 + random.gammavariate(8, 2.5)
            rows.append({
                "Team": team_name,
                "Conf": "X",
                "AdjOE": round(adj_oe, 1),
                "AdjDE": round(adj_de, 1),
                "Barthag": round(random.betavariate(2, 5), 3),
                "EFG_O": round(45 + random.gammavariate(5, 2), 1),
                "EFG_D": round(45 + random.gammavariate(5, 2), 1),
                "WAB": round(random.gammavariate(2, 1) - 1, 2),
                "Postseason": "CHAMP" if (year == 2024 and i == 0) else "",
                "Season": year,
            })
    combined = pd.DataFrame(rows)
    combined = build_combined(combined)
    combined.to_csv(out_path, index=False)
    print(f"Wrote demo data: {len(combined)} rows to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Scrape BartTorvik or write demo CSV.")
    parser.add_argument("--demo", action="store_true", help="Skip scraping; write synthetic ncaa_data.csv")
    parser.add_argument("--enrich-2026", dest="enrich_2026", action="store_true", help="Fetch 2026 team_results + Four Factors, merge on Team, write ncaa_2026.csv")
    args = parser.parse_args()

    if args.demo:
        write_demo_csv()
        return

    if args.enrich_2026:
        session = requests.Session()
        df = get_2026_enriched(session)
        if df is None:
            print("2026 fetch failed (base team_results unavailable).")
            return
        out_path = "ncaa_2026.csv"
        cols = [c for c in ["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE", "is_champion"] if c in df.columns]
        df[cols].to_csv(out_path, index=False)
        print(f"Wrote 2026 enriched data: {len(df)} rows to {out_path}")
        return

    years = [y for y in range(2015, 2026) if y != 2020]
    frames = []
    session = requests.Session()

    for year in years:
        print(f"Fetching {year}...")
        df = fetch_year(year, session)
        df = map_columns(df)
        df["Season"] = year
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = build_combined(combined)

    out_path = "ncaa_data.csv"
    combined.to_csv(out_path, index=False)
    print(f"Saved {len(combined)} rows to {out_path}")


if __name__ == "__main__":
    main()
