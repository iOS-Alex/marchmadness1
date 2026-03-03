"""
2025 NCAA Tournament backtest (64-team field) using the live /predict logic.

Inputs (Kaggle + your existing dataset):
- MTeams.csv
- MNCAATourneySeeds.csv
- MNCAATourneyDetailedResults.csv
- MRegularSeasonDetailedResults.csv (for tempo + turnover metrics)
- ncaa_data.csv (for AdjOE/AdjDE/AdjEM/WAB and eFG% for Season 2025)

Output:
- Brier Score for the tournament (games in the 64-team bracket, excluding First Four)
- Biggest misses where model gave >75% to a team that lost
- Validation checks requested by user
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parent
API_URL = "http://localhost:8000/predict"

REQUESTED_SEASON = 2025
SEASON = REQUESTED_SEASON

PATH_TEAMS = ROOT / "MTeams.csv"
PATH_SEEDS = ROOT / "MNCAATourneySeeds.csv"
PATH_TOURNEY = ROOT / "MNCAATourneyDetailedResults.csv"
PATH_REGSEASON = ROOT / "MRegularSeasonDetailedResults.csv"
PATH_BART = ROOT / "ncaa_data.csv"  # kept for compatibility, but backtest uses Kaggle season data for stats


def _seed_num(seed_str: str) -> int:
    """Parse numeric seed from e.g. 'W01', 'X16a' -> 1, 16."""
    s = str(seed_str).strip()
    return int(s[1:3])


def _is_playin(seed_str: str) -> bool:
    """True for First Four play-in seeds like 'W16a' or 'X11b'."""
    s = str(seed_str).strip()
    return s.endswith("a") or s.endswith("b")


@dataclass(frozen=True)
class GameProb:
    season: int
    day: int
    winner: str
    loser: str
    p_winner: float
    p_loser: float


def load_team_names() -> Dict[int, str]:
    df = pd.read_csv(PATH_TEAMS)
    return {int(r.TeamID): str(r.TeamName) for r in df.itertuples(index=False)}


def load_field_64(team_names: Dict[int, str]) -> pd.DataFrame:
    """
    Build the 64-team field + seeds from MNCAATourneySeeds.csv for Season 2025.
    Excludes play-in seeds (a/b).
    """
    seeds = pd.read_csv(PATH_SEEDS)
    seeds = seeds[seeds["Season"] == SEASON].copy()
    seeds["Seed"] = seeds["Seed"].astype(str)
    seeds["SeedNum"] = seeds["Seed"].apply(_seed_num)
    seeds["Region"] = seeds["Seed"].str[0]
    seeds["TeamName"] = seeds["TeamID"].map(team_names)
    missing = seeds[seeds["TeamName"].isna()]
    if not missing.empty:
        raise RuntimeError(f"Missing TeamName for some TeamIDs: {missing[['TeamID','Seed']].head(10).to_dict(orient='records')}")

    # 2025 has First Four play-ins (a/b). The 64-team bracket includes the 4 play-in winners.
    non_playin = seeds[~seeds["Seed"].apply(_is_playin)].copy()
    playin = seeds[seeds["Seed"].apply(_is_playin)].copy()

    if len(non_playin) not in (60, 64):
        print(f"WARNING: unexpected non-playin seed count: {len(non_playin)}")

    if playin.empty:
        return non_playin[["TeamID", "TeamName", "Seed", "SeedNum", "Region"]].reset_index(drop=True)

    tourney = pd.read_csv(PATH_TOURNEY)
    tourney = tourney[tourney["Season"] == SEASON].copy()

    # Group play-ins by (Region, SeedNum): e.g., ('W', 16) has two teams W16a and W16b
    winners_rows = []
    for (region, seed_num), g in playin.groupby(["Region", "SeedNum"]):
        teams = [int(x) for x in g["TeamID"].tolist()]
        if len(teams) != 2:
            continue
        a, b = teams[0], teams[1]
        match = tourney[
            ((tourney["WTeamID"] == a) & (tourney["LTeamID"] == b))
            | ((tourney["WTeamID"] == b) & (tourney["LTeamID"] == a))
        ]
        if match.empty:
            # If not found, skip; field will be incomplete but we'll warn later.
            continue
        row = match.sort_values("DayNum").iloc[0]
        winner_id = int(row["WTeamID"])
        winners_rows.append(
            {
                "TeamID": winner_id,
                "TeamName": team_names[winner_id],
                "Seed": f"{region}{seed_num:02d}",
                "SeedNum": int(seed_num),
                "Region": str(region),
            }
        )

    winners_df = pd.DataFrame(winners_rows)
    field64 = pd.concat(
        [non_playin[["TeamID", "TeamName", "Seed", "SeedNum", "Region"]], winners_df],
        ignore_index=True,
    )
    # Drop any accidental duplicates (can happen if data has oddities)
    field64 = field64.drop_duplicates(subset=["Region", "SeedNum"], keep="last").reset_index(drop=True)
    return field64


def compute_regseason_team_stats(season: int, field: pd.DataFrame) -> pd.DataFrame:
    """
    Compute team stats for a season from MRegularSeasonDetailedResults.csv.

    Outputs (per TeamID):
    - AdjOE, AdjDE, AdjEM: efficiency per 100 possessions (NOT schedule-adjusted)
    - EFG_O, EFG_D: eFG% offense/defense (in percent units, e.g. 52.3)
    - WAB: proxy from win% (scaled) since true WAB is not in Kaggle results
    """
    # Prefer a season-specific file if present (e.g. MRegularSeasonDetailedResults2025.csv),
    # otherwise fall back to the combined Kaggle file filtered by Season.
    seasonal_path = ROOT / f"MRegularSeasonDetailedResults{season}.csv"
    if seasonal_path.is_file():
        reg = pd.read_csv(seasonal_path)
        # Some season-only files may be headerless; apply Kaggle column names if needed.
        if "WTeamID" not in reg.columns and len(reg.columns) == 34:
            reg.columns = [
                "Season",
                "DayNum",
                "WTeamID",
                "WScore",
                "LTeamID",
                "LScore",
                "WLoc",
                "NumOT",
                "WFGM",
                "WFGA",
                "WFGM3",
                "WFGA3",
                "WFTM",
                "WFTA",
                "WOR",
                "WDR",
                "WAst",
                "WTO",
                "WStl",
                "WBlk",
                "WPF",
                "LFGM",
                "LFGA",
                "LFGM3",
                "LFGA3",
                "LFTM",
                "LFTA",
                "LOR",
                "LDR",
                "LAst",
                "LTO",
                "LStl",
                "LBlk",
                "LPF",
            ]
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()
    else:
        if not PATH_REGSEASON.is_file():
            raise SystemExit(
                f"Regular-season file not found for season {season}: "
                f"expected either {seasonal_path.name} or {PATH_REGSEASON.name}"
            )
        reg = pd.read_csv(PATH_REGSEASON)
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()

    def poss(fga, or_, to, fta):
        return fga - or_ + to + 0.475 * fta

    # Winner rows as team perspective
    w = pd.DataFrame(
        {
            "TeamID": reg["WTeamID"],
            "OppID": reg["LTeamID"],
            "PtsFor": reg["WScore"],
            "PtsAg": reg["LScore"],
            "FGM": reg["WFGM"],
            "FGA": reg["WFGA"],
            "FGM3": reg["WFGM3"],
            "OppFGM": reg["LFGM"],
            "OppFGA": reg["LFGA"],
            "OppFGM3": reg["LFGM3"],
            "OR": reg["WOR"],
            "TO": reg["WTO"],
            "FTA": reg["WFTA"],
            "Win": 1,
        }
    )
    # Loser rows as team perspective
    l = pd.DataFrame(
        {
            "TeamID": reg["LTeamID"],
            "OppID": reg["WTeamID"],
            "PtsFor": reg["LScore"],
            "PtsAg": reg["WScore"],
            "FGM": reg["LFGM"],
            "FGA": reg["LFGA"],
            "FGM3": reg["LFGM3"],
            "OppFGM": reg["WFGM"],
            "OppFGA": reg["WFGA"],
            "OppFGM3": reg["WFGM3"],
            "OR": reg["LOR"],
            "TO": reg["LTO"],
            "FTA": reg["LFTA"],
            "Win": 0,
        }
    )
    long = pd.concat([w, l], ignore_index=True)
    long["Poss"] = poss(long["FGA"], long["OR"], long["TO"], long["FTA"])

    # eFG% offense/defense (as fraction), then later convert to percent
    long["eFG_O"] = (long["FGM"] + 0.5 * long["FGM3"]) / long["FGA"].replace(0, math.nan)
    long["eFG_D"] = (long["OppFGM"] + 0.5 * long["OppFGM3"]) / long["OppFGA"].replace(0, math.nan)

    agg = long.groupby("TeamID", as_index=False).agg(
        Games=("Poss", "count"),
        Wins=("Win", "sum"),
        PtsFor=("PtsFor", "sum"),
        PtsAg=("PtsAg", "sum"),
        Poss=("Poss", "sum"),
        eFG_O=("eFG_O", "mean"),
        eFG_D=("eFG_D", "mean"),
    )

    # Keep only tournament field teams
    agg = agg.merge(field[["TeamID"]], on="TeamID", how="inner")

    agg["AdjOE"] = 100.0 * agg["PtsFor"] / agg["Poss"].replace(0, math.nan)
    agg["AdjDE"] = 100.0 * agg["PtsAg"] / agg["Poss"].replace(0, math.nan)
    agg["AdjEM"] = agg["AdjOE"] - agg["AdjDE"]
    agg["EFG_O"] = 100.0 * agg["eFG_O"]
    agg["EFG_D"] = 100.0 * agg["eFG_D"]
    agg["WinPct"] = agg["Wins"] / agg["Games"].replace(0, math.nan)
    # WAB proxy: center at 0 around 0.5 win%, scale by 10
    agg["WAB"] = (agg["WinPct"] - 0.5) * 10.0

    return agg[["TeamID", "AdjOE", "AdjDE", "AdjEM", "EFG_O", "EFG_D", "WAB"]]


def compute_field_def_rank(field: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute defensive rank within the 64-team field (AdjDE ascending)."""
    df = field[["TeamID"]].merge(team_stats[["TeamID", "AdjDE"]], on="TeamID", how="left").dropna(subset=["AdjDE"]).copy()
    df["DefRank"] = df["AdjDE"].rank(method="min", ascending=True).astype(int)
    df = df.rename(columns={"DefRank": "FieldDefRank"})
    return df[["TeamID", "FieldDefRank"]]


def compute_seedline_wab_medians(field: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    """Compute median WAB within each seed line for the current 64-team field."""
    df = field[["TeamID", "SeedNum"]].merge(team_stats[["TeamID", "WAB"]], on="TeamID", how="left").dropna(subset=["SeedNum"]).copy()
    df["SeedNum"] = df["SeedNum"].astype(int)
    med = df.groupby("SeedNum", as_index=False)["WAB"].median().rename(columns={"WAB": "SeedLineWABMedian"})
    return df[["TeamID", "SeedNum"]].merge(med, on="SeedNum", how="left")[["TeamID", "SeedLineWABMedian"]]


def compute_tempo_and_turnovers(season: int, field: pd.DataFrame) -> pd.DataFrame:
    """
    Compute play-style metrics from MRegularSeasonDetailedResults.csv:
    - possessions per game (tempo proxy)
    - TOR (turnover rate): TO / possessions
    - TOVM (turnover margin per game): opp_TO - own_TO

    Returns DataFrame with columns: TeamID, Tempo, TOR, TOVM, TempoBucket
    where TempoBucket is slow/fast by quartiles across the 64-team field.
    """
    seasonal_path = ROOT / f"MRegularSeasonDetailedResults{season}.csv"
    if seasonal_path.is_file():
        reg = pd.read_csv(seasonal_path)
        if "WTeamID" not in reg.columns and len(reg.columns) == 34:
            reg.columns = [
                "Season",
                "DayNum",
                "WTeamID",
                "WScore",
                "LTeamID",
                "LScore",
                "WLoc",
                "NumOT",
                "WFGM",
                "WFGA",
                "WFGM3",
                "WFGA3",
                "WFTM",
                "WFTA",
                "WOR",
                "WDR",
                "WAst",
                "WTO",
                "WStl",
                "WBlk",
                "WPF",
                "LFGM",
                "LFGA",
                "LFGM3",
                "LFGA3",
                "LFTM",
                "LFTA",
                "LOR",
                "LDR",
                "LAst",
                "LTO",
                "LStl",
                "LBlk",
                "LPF",
            ]
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()
    else:
        if not PATH_REGSEASON.is_file():
            raise SystemExit(
                f"Regular-season file not found for season {season}: "
                f"expected either {seasonal_path.name} or {PATH_REGSEASON.name}"
            )
        reg = pd.read_csv(PATH_REGSEASON)
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()

    # Build a long form for both winner and loser rows as "team perspective"
    # possessions estimate: FGA - OR + TO + 0.475*FTA
    def poss(fga, or_, to, fta):
        return fga - or_ + to + 0.475 * fta

    w = pd.DataFrame(
        {
            "TeamID": reg["WTeamID"],
            "OppID": reg["LTeamID"],
            "FGA": reg["WFGA"],
            "OR": reg["WOR"],
            "TO": reg["WTO"],
            "FTA": reg["WFTA"],
            "OppTO": reg["LTO"],
        }
    )
    l = pd.DataFrame(
        {
            "TeamID": reg["LTeamID"],
            "OppID": reg["WTeamID"],
            "FGA": reg["LFGA"],
            "OR": reg["LOR"],
            "TO": reg["LTO"],
            "FTA": reg["LFTA"],
            "OppTO": reg["WTO"],
        }
    )
    long = pd.concat([w, l], ignore_index=True)
    long["Poss"] = poss(long["FGA"], long["OR"], long["TO"], long["FTA"])
    long["TOR"] = long["TO"] / long["Poss"].replace(0, math.nan)
    long["TOVM"] = long["OppTO"] - long["TO"]

    # Aggregate to team averages
    agg = long.groupby("TeamID", as_index=False).agg(
        Tempo=("Poss", "mean"),
        TOR=("TOR", "mean"),
        TOVM=("TOVM", "mean"),
        Games=("Poss", "count"),
    )

    # Keep only tournament field teams
    agg = agg.merge(field[["TeamID"]], on="TeamID", how="inner")
    tempos = agg["Tempo"].dropna()
    if tempos.empty:
        agg["TempoBucket"] = None
        return agg[["TeamID", "Tempo", "TOR", "TOVM", "TempoBucket"]]

    slow_cut = float(tempos.quantile(0.25))
    fast_cut = float(tempos.quantile(0.75))

    def bucket(t: float) -> str | None:
        if pd.isna(t):
            return None
        if t <= slow_cut:
            return "slow"
        if t >= fast_cut:
            return "fast"
        return None

    agg["TempoBucket"] = agg["Tempo"].apply(bucket)
    return agg[["TeamID", "Tempo", "TOR", "TOVM", "TempoBucket"]]


def compute_wab_trend_proxy(season: int, field: pd.DataFrame) -> pd.DataFrame:
    """
    Proxy for "WAB trend" from regular-season results:
    (last 10 games win% - season win%) * 10.0
    Negative implies recent slump.
    """
    seasonal_path = ROOT / f"MRegularSeasonDetailedResults{season}.csv"
    if seasonal_path.is_file():
        reg = pd.read_csv(seasonal_path)
        if "WTeamID" not in reg.columns and len(reg.columns) == 34:
            reg.columns = [
                "Season",
                "DayNum",
                "WTeamID",
                "WScore",
                "LTeamID",
                "LScore",
                "WLoc",
                "NumOT",
                "WFGM",
                "WFGA",
                "WFGM3",
                "WFGA3",
                "WFTM",
                "WFTA",
                "WOR",
                "WDR",
                "WAst",
                "WTO",
                "WStl",
                "WBlk",
                "WPF",
                "LFGM",
                "LFGA",
                "LFGM3",
                "LFGA3",
                "LFTM",
                "LFTA",
                "LOR",
                "LDR",
                "LAst",
                "LTO",
                "LStl",
                "LBlk",
                "LPF",
            ]
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()
    else:
        reg = pd.read_csv(PATH_REGSEASON)
        if "Season" in reg.columns:
            reg = reg[reg["Season"] == season].copy()

    w = pd.DataFrame({"TeamID": reg["WTeamID"], "DayNum": reg["DayNum"], "Win": 1})
    l = pd.DataFrame({"TeamID": reg["LTeamID"], "DayNum": reg["DayNum"], "Win": 0})
    long = pd.concat([w, l], ignore_index=True).sort_values(["TeamID", "DayNum"])

    season_wp = long.groupby("TeamID", as_index=False)["Win"].mean().rename(columns={"Win": "SeasonWP"})

    def last10_mean(s: pd.Series) -> float:
        tail = s.tail(10)
        return float(tail.mean()) if not tail.empty else float("nan")

    last10 = long.groupby("TeamID")["Win"].apply(last10_mean).reset_index().rename(columns={"Win": "Last10WP"})
    out = season_wp.merge(last10, on="TeamID", how="left")
    out = out.merge(field[["TeamID"]], on="TeamID", how="inner")
    out["WAB_Trend"] = (out["Last10WP"] - out["SeasonWP"]) * 10.0
    return out[["TeamID", "WAB_Trend"]]


def build_team_payloads(
    field: pd.DataFrame,
    team_features: pd.DataFrame,
    styles: pd.DataFrame,
    trends: pd.DataFrame | None = None,
) -> Dict[str, dict]:
    """
    Create TeamInput-compatible payloads keyed by team name for /predict.
    Joins BartTorvik features by TeamName, and play-style by TeamID.
    """
    df = field.merge(styles, on="TeamID", how="left")
    df = df.merge(team_features, on="TeamID", how="left")
    if trends is not None:
        df = df.merge(trends, on="TeamID", how="left")

    payloads: Dict[str, dict] = {}
    for r in df.itertuples(index=False):
        name = str(r.TeamName)
        payloads[name] = {
            "name": name,
            "Season": SEASON,
            "Seed": int(r.SeedNum) if not pd.isna(r.SeedNum) else None,
            "WAB_Trend": float(r.WAB_Trend) if hasattr(r, "WAB_Trend") and not pd.isna(getattr(r, "WAB_Trend")) else None,
            "FieldDefRank": int(r.FieldDefRank) if hasattr(r, "FieldDefRank") and not pd.isna(getattr(r, "FieldDefRank")) else None,
            "SeedLineWABMedian": float(r.SeedLineWABMedian)
            if hasattr(r, "SeedLineWABMedian") and not pd.isna(getattr(r, "SeedLineWABMedian"))
            else None,
            "AdjOE": float(r.AdjOE) if not pd.isna(r.AdjOE) else 110.0,
            "AdjDE": float(r.AdjDE) if not pd.isna(r.AdjDE) else 100.0,
            "AdjEM": float(r.AdjEM) if not pd.isna(r.AdjEM) else 10.0,
            "EFG_O": float(r.EFG_O) if not pd.isna(r.EFG_O) else 50.0,
            "EFG_D": float(r.EFG_D) if not pd.isna(r.EFG_D) else 50.0,
            "WAB": float(r.WAB) if not pd.isna(r.WAB) else 0.0,
            "TempoBucket": (str(r.TempoBucket) if not pd.isna(r.TempoBucket) else None),
            "TOVM": float(r.TOVM) if not pd.isna(r.TOVM) else None,
            "TOR": float(r.TOR) if not pd.isna(r.TOR) else None,
        }
    return payloads


def load_tourney_games_2025(team_names: Dict[int, str], field64: pd.DataFrame) -> pd.DataFrame:
    """
    Load tourney games for Season 2025 and restrict to games where both teams are in the 64-team field
    (excludes First Four automatically).
    """
    games = pd.read_csv(PATH_TOURNEY)
    games = games[games["Season"] == SEASON].copy()
    field_ids = set(int(x) for x in field64["TeamID"].tolist())
    games = games[games["WTeamID"].isin(field_ids) & games["LTeamID"].isin(field_ids)].copy()

    games["WTeamName"] = games["WTeamID"].map(team_names)
    games["LTeamName"] = games["LTeamID"].map(team_names)
    return games[["Season", "DayNum", "WTeamID", "WTeamName", "LTeamID", "LTeamName", "WScore", "LScore"]].reset_index(drop=True)


def call_predict(payload_a: dict, payload_b: dict, session: requests.Session) -> float:
    """Return P(team_a wins) from /predict for full TeamInput payloads."""
    r = session.post(API_URL, json={"team_a": payload_a, "team_b": payload_b}, timeout=20)
    r.raise_for_status()
    data = r.json()
    return float(data["team_a"]["win_probability"])


def _round_from_day(day: int) -> int | None:
    """
    Approximate tournament round from Kaggle DayNum.
    Common mapping:
    - 136-137: Round of 64
    - 138-139: Round of 32
    - 143-144: Sweet 16
    - 145-146: Elite 8
    - 152-153: Final Four
    - 154: Championship
    """
    if 136 <= day <= 137:
        return 1
    if 138 <= day <= 139:
        return 2
    if 143 <= day <= 144:
        return 3
    if 145 <= day <= 146:
        return 4
    if 152 <= day <= 153:
        return 5
    if day == 154:
        return 6
    return None


def brier_score(game_probs: List[GameProb]) -> float:
    if not game_probs:
        return float("nan")
    # outcome is always 1 for winner; brier = mean((p_winner - 1)^2)
    return sum((gp.p_winner - 1.0) ** 2 for gp in game_probs) / len(game_probs)


def main() -> None:
    # Core Kaggle inputs; regular-season file is handled per-season below.
    for p in (PATH_TEAMS, PATH_SEEDS, PATH_TOURNEY):
        if not p.is_file():
            raise SystemExit(f"Missing required file: {p}")

    global SEASON
    team_names = load_team_names()

    # If requested season isn't present in tourney detailed results, fall back to latest available.
    tourney_all = pd.read_csv(PATH_TOURNEY, usecols=["Season"])
    available_max = int(tourney_all["Season"].max())
    if SEASON > available_max:
        print(f"WARNING: Requested Season {SEASON} not found in MNCAATourneyDetailedResults.csv (max={available_max}).")
        print(f"Falling back to Season {available_max} for backtest.")
        SEASON = available_max

    field64 = load_field_64(team_names)
    team_stats = compute_regseason_team_stats(SEASON, field64)
    styles = compute_tempo_and_turnovers(SEASON, field64)
    trends = compute_wab_trend_proxy(SEASON, field64)
    defr = compute_field_def_rank(field64, team_stats)
    seedmed = compute_seedline_wab_medians(field64, team_stats)
    trends = trends.merge(defr, on="TeamID", how="left").merge(seedmed, on="TeamID", how="left")
    payloads = build_team_payloads(field64, team_stats, styles, trends=trends)
    games = load_tourney_games_2025(team_names, field64)

    print(f"{SEASON} field size: {len(field64)} teams")
    print(f"{SEASON} bracket games (64-team): {len(games)} (expected 63)")

    sess = requests.Session()
    results: List[GameProb] = []
    biggest_misses: List[Tuple[float, str, str, int]] = []  # (p_loser, loser, winner, day)

    for r in games.itertuples(index=False):
        w = str(r.WTeamName)
        l = str(r.LTeamName)
        rnd = _round_from_day(int(r.DayNum))
        pa = dict(payloads[w])
        pb = dict(payloads[l])
        pa["Round"] = rnd
        pb["Round"] = rnd
        p_w = call_predict(pa, pb, sess)
        p_w = max(0.0, min(1.0, p_w))
        p_l = 1.0 - p_w
        results.append(GameProb(season=SEASON, day=int(r.DayNum), winner=w, loser=l, p_winner=p_w, p_loser=p_l))
        if p_l > 0.75:
            biggest_misses.append((p_l, l, w, int(r.DayNum)))

    bs = brier_score(results)
    print("\n=== Performance Report ===")
    print(f"Brier score (tournament): {bs:.4f} over {len(results)} games")

    print("\n=== Biggest Misses (model gave >75% to a loser) ===")
    biggest_misses.sort(reverse=True, key=lambda x: x[0])
    for p_l, loser, winner, day in biggest_misses[:15]:
        print(f"Day {day:3d}: {loser} was {p_l*100:5.1f}% but lost to {winner}")

    if games.empty:
        print("No 64-team bracket games were found. Check that SEASON matches your Kaggle files.")
        return

    # --- Validation checks ---
    print("\n=== Validation Checks ===")
    if REQUESTED_SEASON != SEASON:
        print(f"NOTE: Requested Season {REQUESTED_SEASON} not available in results; checks below run on Season {SEASON}.")

    # Championship check: Florida vs Houston
    champ = games.sort_values("DayNum", ascending=False).iloc[0]
    champ_w = str(champ.WTeamName)
    champ_l = str(champ.LTeamName)
    if {champ_w, champ_l} == {"Florida", "Houston"}:
        p_florida = call_predict(payloads["Florida"], payloads["Houston"], sess)
        favored = "Florida" if p_florida >= 0.5 else "Houston"
        print(f"Championship (Florida vs Houston): favored={favored} (P(Florida)={p_florida:.3f})")
    else:
        print(f"Championship game detected as: {champ_w} vs {champ_l} (not Florida/Houston).")

    # Upset detection: Arkansas (#10) over Kansas (#7) – verify the model's probability if that matchup exists.
    ark_ks = games[
        ((games["WTeamName"] == "Arkansas") & (games["LTeamName"] == "Kansas"))
        | ((games["WTeamName"] == "Kansas") & (games["LTeamName"] == "Arkansas"))
    ]
    if not ark_ks.empty:
        g = ark_ks.iloc[0]
        p_ark = call_predict(payloads["Arkansas"], payloads["Kansas"], sess)
        print(f"Arkansas vs Kansas: P(Arkansas)={p_ark:.3f} (model {'flags upset' if p_ark>0.5 else 'does not flag upset'})")
    else:
        print(f"Arkansas vs Kansas matchup not found in {SEASON} 64-team game list.")

    # Efficiency monsters: #1 seeds Auburn, Duke, Houston, Florida to reach Final Four
    targets = ["Auburn", "Duke", "Houston", "Florida"]
    games_by_team = {t: games[(games["WTeamName"] == t) | (games["LTeamName"] == t)].sort_values("DayNum") for t in targets}
    for t in targets:
        tg = games_by_team[t]
        if tg.empty:
            print(f"{t}: no games found in 2025 bracket list.")
            continue
        favored_all = True
        for row in tg.itertuples(index=False):
            opp = str(row.LTeamName) if str(row.WTeamName) == t else str(row.WTeamName)
            p_t = call_predict(payloads[t], payloads[opp], sess)
            if p_t < 0.5:
                favored_all = False
                break
        status = "favored in every played game" if favored_all else "NOT favored in at least one played game"
        print(f"{t}: {status} (played {len(tg)} games)")


if __name__ == "__main__":
    main()

