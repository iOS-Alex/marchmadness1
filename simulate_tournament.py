"""
Monte Carlo 64-team tournament simulator.

Requirements:
- Run while the FastAPI server in main.py is up on http://localhost:8000.
- Uses /predict for every matchup so all current math (AdjEM weights, defensive eFG%, Experience, penalties) is honored.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

from sos_parser import get_experience_for_team


API_URL = "http://localhost:8000/predict"
N_SIMULATIONS = 10_000

BRACKET_R64_PAIRS: List[Tuple[int, int]] = [
    (0, 15),
    (7, 8),
    (3, 12),
    (4, 11),
    (1, 14),
    (6, 9),
    (2, 13),
    (5, 10),
]

REGIONS = ["East", "West", "Midwest", "South"]


def load_teams_and_seeds(path: Path = Path("ncaa_2026.csv")) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, int]]:
    """
    Load the top 64 teams by WAB from ncaa_2026.csv and assign them to regions/seeds
    in the same way /bracket_seeds does (sorted by WAB, then split into 4 chunks of 16).

    Returns:
    - df_indexed: DataFrame indexed by Team for stat lookups (AdjEM, EFG_D, etc.)
    - team_region: team -> region name
    - team_seed: team -> seed (1..16)
    """
    if not path.is_file():
        raise SystemExit(f"ncaa_2026.csv not found at {path}. Run get_data.py --enrich-2026 first.")

    df = pd.read_csv(path)
    for col in ("Team", "WAB"):
        if col not in df.columns:
            raise SystemExit(f"Expected column '{col}' in {path}, found: {list(df.columns)}")

    df_sorted = df.sort_values("WAB", ascending=False).head(64).reset_index(drop=True)

    team_region: Dict[str, str] = {}
    team_seed: Dict[str, int] = {}

    for i, region in enumerate(REGIONS):
        block = df_sorted.iloc[i * 16 : (i + 1) * 16]
        for j, row in enumerate(block.itertuples(index=False)):
            team = str(row.Team)
            seed = j + 1  # 1..16 within region
            team_region[team] = region
            team_seed[team] = seed

    df_indexed = df_sorted.set_index("Team")
    return df_indexed, team_region, team_seed


def fetch_win_probability(team_a: str, team_b: str, session: requests.Session) -> float:
    """Call /predict(team_a, team_b) and return P(team_a wins)."""
    payload = {"team_a": team_a, "team_b": team_b}
    r = session.post(API_URL, json=payload, timeout=10)
    r.raise_for_status()
    data = r.json()
    pa = float(data["team_a"]["win_probability"])
    # Guard against any numerical weirdness
    pa = max(0.0, min(1.0, pa))
    return pa


def precompute_matchup_matrix(teams: List[str]) -> Dict[Tuple[str, str], float]:
    """
    Precompute P(A beats B) for all ordered pairs (A,B) of the 64 teams by calling /predict once per unordered pair.
    """
    print(f"Precomputing matchup matrix for {len(teams)} teams (about {len(teams) * (len(teams) - 1) // 2} requests)...")
    probs: Dict[Tuple[str, str], float] = {}
    sess = requests.Session()

    n = len(teams)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = teams[i], teams[j]
            pa = fetch_win_probability(a, b, sess)
            probs[(a, b)] = pa
            probs[(b, a)] = 1.0 - pa
        if (i + 1) % 8 == 0:
            print(f"  finished {i + 1}/{n} base teams...")

    return probs


def simulate_game(
    team_a: str,
    team_b: str,
    probs: Dict[Tuple[str, str], float],
    rng: random.Random,
    team_seed: Dict[str, int],
    upset_counter: Counter,
) -> str:
    """
    Simulate a single game between team_a and team_b using the precomputed win probabilities.
    Track "upsets" where a higher seed (numerically larger) beats a lower seed, and only
    count them toward the Cinderella score if the winner is a double-digit seed (>=10).
    """
    if team_a == team_b:
        return team_a

    key = (team_a, team_b)
    if key not in probs:
        raise RuntimeError(f"No win probability cached for matchup: {team_a} vs {team_b}")
    p_a = probs[key]
    winner = team_a if rng.random() < p_a else team_b

    seed_a = team_seed.get(team_a)
    seed_b = team_seed.get(team_b)
    if seed_a is not None and seed_b is not None and seed_a != seed_b:
        # Lower numerical seed = stronger team
        winner_seed = team_seed[winner]
        loser = team_b if winner == team_a else team_a
        loser_seed = team_seed[loser]
        if winner_seed > loser_seed:
            # Underdog upset; track only for double-digit seeds
            if winner_seed >= 10:
                upset_counter[winner] += 1

    return winner


def simulate_region(
    region_teams: List[str],
    probs: Dict[Tuple[str, str], float],
    rng: random.Random,
    team_seed: Dict[str, int],
    upset_counter: Counter,
) -> str:
    """Simulate a 16-team single-elimination regional (Round of 64 to Regional champion)."""
    if len(region_teams) != 16:
        raise ValueError(f"Expected 16 teams in a region, got {len(region_teams)}")

    # Round of 64
    r64_winners: List[str] = []
    for idx_a, idx_b in BRACKET_R64_PAIRS:
        a = region_teams[idx_a]
        b = region_teams[idx_b]
        winner = simulate_game(a, b, probs, rng, team_seed, upset_counter)
        r64_winners.append(winner)

    # Round of 32: pair winners 0-1, 2-3, 4-5, 6-7
    r32_winners: List[str] = []
    for i in range(0, 8, 2):
        a = r64_winners[i]
        b = r64_winners[i + 1]
        winner = simulate_game(a, b, probs, rng, team_seed, upset_counter)
        r32_winners.append(winner)

    # Sweet 16: pair winners 0-1, 2-3
    r16_winners: List[str] = []
    for i in range(0, 4, 2):
        a = r32_winners[i]
        b = r32_winners[i + 1]
        winner = simulate_game(a, b, probs, rng, team_seed, upset_counter)
        r16_winners.append(winner)

    # Elite 8 (regional final): winners 0 vs 1
    champ = simulate_game(r16_winners[0], r16_winners[1], probs, rng, team_seed, upset_counter)
    return champ


def run_monte_carlo(
    df_indexed: pd.DataFrame,
    team_region: Dict[str, str],
    team_seed: Dict[str, int],
    probs: Dict[Tuple[str, str], float],
    n_sims: int = N_SIMULATIONS,
) -> Tuple[Counter, Counter, Counter]:
    """
    Run n_sims tournaments and return:
    - final_four_counts[team]
    - champion_counts[team]
    - upset_counts[team] (only counts for double-digit seeds, used for Cinderella score)
    """
    rng = random.Random(42)
    final_four_counts: Counter = Counter()
    champion_counts: Counter = Counter()
    upset_counts: Counter = Counter()

    # Pre-compute region -> ordered list of its 16 teams (by seed)
    region_to_teams: Dict[str, List[str]] = {r: [None] * 16 for r in REGIONS}  # type: ignore[assignment]
    for team, region in team_region.items():
        seed = team_seed[team]
        region_to_teams[region][seed - 1] = team

    for region, teams in region_to_teams.items():
        if any(t is None for t in teams):
            missing = [i + 1 for i, t in enumerate(teams) if t is None]
            raise RuntimeError(f"Region '{region}' missing teams for seeds: {missing}")

    print(f"Running {n_sims:,} Monte Carlo simulations of the full bracket...")
    for sim in range(1, n_sims + 1):
        # 1) Simulate each region
        regional_champs: Dict[str, str] = {}
        for region in REGIONS:
            champ = simulate_region(region_to_teams[region], probs, rng, team_seed, upset_counts)
            regional_champs[region] = champ
            final_four_counts[champ] += 1

        # 2) Final Four pairings: East vs West, Midwest vs South (same as bracket.html)
        east = regional_champs["East"]
        west = regional_champs["West"]
        mid = regional_champs["Midwest"]
        south = regional_champs["South"]

        ff_left = simulate_game(east, west, probs, rng, team_seed, upset_counts)
        ff_right = simulate_game(mid, south, probs, rng, team_seed, upset_counts)

        # 3) Championship
        champion = simulate_game(ff_left, ff_right, probs, rng, team_seed, upset_counts)
        champion_counts[champion] += 1

        if sim % 1000 == 0:
            print(f"  completed {sim:,}/{n_sims:,} simulations...")

    return final_four_counts, champion_counts, upset_counts


def compute_cinderella_scores(
    df_indexed: pd.DataFrame,
    team_seed: Dict[str, int],
    upset_counts: Counter,
) -> List[Tuple[str, int, float, float]]:
    """
    For all double-digit seeds (>=10), compute a Cinderella score based on:
    - Number of upsets in simulations
    - Experience (Elite % from sos_data.txt)
    - Defensive eFG% (lower is better)

    Returns a list of (team, upsets, experience, efg_d) sorted by:
    - Upsets (descending)
    - Experience (descending)
    - Defensive eFG% (ascending)
    """
    rows: List[Tuple[str, int, float, float]] = []
    for team, seed in team_seed.items():
        if seed < 10:
            continue  # only double-digit seeds
        upsets = upset_counts.get(team, 0)
        try:
            exp = get_experience_for_team(team) or 0.0
        except Exception:
            exp = 0.0
        try:
            efg_d = float(df_indexed.loc[team, "EFG_D"])
        except Exception:
            efg_d = 999.0  # treat unknown as terrible defense
        rows.append((team, upsets, float(exp), efg_d))

    rows.sort(key=lambda x: (x[1], x[2], -x[3] * 0.0 - x[3]), reverse=False)
    # The sort key above is a bit awkward; easier to sort with explicit tuple:
    rows.sort(key=lambda x: (-x[1], -x[2], x[3]))
    return rows


def print_probability_report(
    df_indexed: pd.DataFrame,
    team_region: Dict[str, str],
    team_seed: Dict[str, int],
    final_four_counts: Counter,
    champion_counts: Counter,
    upset_counts: Counter,
    n_sims: int,
) -> None:
    print("\n=== Final Four Odds (Top 16) ===")
    ff_items = [
        (team, count / n_sims * 100.0)
        for team, count in final_four_counts.most_common()
    ]
    for team, pct in ff_items[:16]:
        region = team_region.get(team, "?")
        seed = team_seed.get(team, "?")
        print(f"{team:25s}  ({region} {seed:>2})  Final Four: {pct:6.2f}%")

    print("\n=== Champion Probability (Top 16) ===")
    champ_items = [
        (team, count / n_sims * 100.0)
        for team, count in champion_counts.most_common()
    ]
    for team, pct in champ_items[:16]:
        region = team_region.get(team, "?")
        seed = team_seed.get(team, "?")
        print(f"{team:25s}  ({region} {seed:>2})  Champion:   {pct:6.2f}%")

    print("\n=== Cinderella Score (Double-Digit Seeds) ===")
    cinders = compute_cinderella_scores(df_indexed, team_seed, upset_counts)
    if not cinders:
        print("No double-digit seeds in the field?")
        return

    print(f"{'Team':25s}  {'Seed':>4s}  {'Upsets':>6s}  {'Exp%':>6s}  {'Def eFG%':>8s}")
    for team, upsets, exp, efg_d in cinders[:10]:
        seed = team_seed[team]
        print(f"{team:25s}  {seed:4d}  {upsets:6d}  {exp:6.1f}  {efg_d:8.1f}")

    best_cinderella = cinders[0]
    print(
        f"\nCinderella of the tournament: {best_cinderella[0]} "
        f"(seed {team_seed[best_cinderella[0]]}, {best_cinderella[1]} upsets, "
        f"Experience {best_cinderella[2]:.1f}%, Def eFG% {best_cinderella[3]:.1f})"
    )


def main() -> None:
    df_indexed, team_region, team_seed = load_teams_and_seeds()
    teams = list(team_region.keys())

    probs = precompute_matchup_matrix(teams)

    final_four_counts, champion_counts, upset_counts = run_monte_carlo(
        df_indexed=df_indexed,
        team_region=team_region,
        team_seed=team_seed,
        probs=probs,
        n_sims=N_SIMULATIONS,
    )

    print_probability_report(
        df_indexed=df_indexed,
        team_region=team_region,
        team_seed=team_seed,
        final_four_counts=final_four_counts,
        champion_counts=champion_counts,
        upset_counts=upset_counts,
        n_sims=N_SIMULATIONS,
    )


if __name__ == "__main__":
    main()

