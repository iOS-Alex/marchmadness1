from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import requests

import backtest_2025 as bt


ROOT = Path(__file__).resolve().parent
API_URL = "http://localhost:8000/predict"


def main() -> None:
    tn = bt.load_team_names()
    bt.SEASON = 2024
    field = bt.load_field_64(tn)
    stats = bt.compute_regseason_team_stats(2024, field)
    styles = bt.compute_tempo_and_turnovers(2024, field)
    trends = bt.compute_wab_trend_proxy(2024, field)
    defr = bt.compute_field_def_rank(field, stats)
    seedmed = bt.compute_seedline_wab_medians(field, stats)
    trends = trends.merge(defr, on="TeamID", how="left").merge(seedmed, on="TeamID", how="left")
    payloads = bt.build_team_payloads(field, stats, styles, trends=trends)
    games = bt.load_tourney_games_2025(tn, field)  # uses bt.SEASON internally

    sess = requests.Session()

    def find_team_key(name: str) -> str | None:
        for k in payloads.keys():
            if k.lower() == name.lower():
                return k
        for k in payloads.keys():
            if name.lower() in k.lower():
                return k
        return None

    # Target upsets
    for a, b in [("Kentucky", "Oakland"), ("Auburn", "Yale")]:
        ka = find_team_key(a)
        kb = find_team_key(b)
        if not ka or not kb:
            print(f"Could not find teams for matchup {a} vs {b}: {ka}, {kb}")
            continue
        pa = dict(payloads[ka])
        pb = dict(payloads[kb])
        pa["Round"] = 1
        pb["Round"] = 1
        r = sess.post(API_URL, json={"team_a": pa, "team_b": pb}, timeout=20)
        r.raise_for_status()
        p = float(r.json()["team_a"]["win_probability"])
        print(f"{ka} vs {kb}: P({ka}) = {p:.4f}")

    # NC State tracking
    print("\nNC State (TeamID 1301) path:")
    ncs_id = 1301
    nc_name = tn.get(ncs_id, "NC State")
    ncs_games = games[(games["WTeamID"] == ncs_id) | (games["LTeamID"] == ncs_id)].copy()
    ncs_games = ncs_games.sort_values("DayNum")
    if ncs_games.empty:
        print("No NC State games found for 2024.")
        return
    for row in ncs_games.itertuples(index=False):
        day = int(row.DayNum)
        rnd = bt._round_from_day(day)
        if row.WTeamID == ncs_id:
            opp_name = row.LTeamName
        else:
            opp_name = row.WTeamName
        k_nc = find_team_key(nc_name)
        k_opp = find_team_key(opp_name)
        if not k_nc or not k_opp:
            print(f"  Day {day}: vs {opp_name} (missing payload key)")
            continue
        pa = dict(payloads[k_nc])
        pb = dict(payloads[k_opp])
        pa["Round"] = rnd
        pb["Round"] = rnd
        r = sess.post(API_URL, json={"team_a": pa, "team_b": pb}, timeout=20)
        r.raise_for_status()
        data = r.json()
        p_nc = float(data["team_a"]["win_probability"])
        coef_a = data.get("coefficients_a") or {}
        coef_b = data.get("coefficients_b") or {}
        exp_nc = coef_a.get("Experience")
        exp_opp = coef_b.get("Experience")
        seed_nc = pa.get("Seed")
        seed_opp = pb.get("Seed")
        field_def_rank_nc = pa.get("FieldDefRank")
        stopper_trigger = False
        if (
            seed_nc is not None
            and seed_opp is not None
            and exp_nc is not None
            and exp_opp is not None
            and field_def_rank_nc is not None
        ):
            try:
                sa = int(seed_nc)
                sb = int(seed_opp)
            except Exception:
                sa = sb = None
            if sa is not None and sb is not None and sa >= 10 and sa > sb:
                if field_def_rank_nc <= 30 and float(exp_nc) > float(exp_opp):
                    stopper_trigger = True
        stopper_str = "YES" if stopper_trigger else "no"
        print(
            f"  Day {day} (Round {rnd}): vs {opp_name}, "
            f"P(NC State)={p_nc:.4f}, Seed={seed_nc}, OppSeed={seed_opp}, "
            f"FieldDefRank={field_def_rank_nc}, ExpNC={exp_nc}, ExpOpp={exp_opp}, "
            f"Underseeded Stopper={stopper_str}"
        )


if __name__ == "__main__":
    main()

