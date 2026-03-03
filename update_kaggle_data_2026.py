
import pandas as pd
import numpy as np
import os

def update_kaggle_data_2026(target_dir="data/kaggle_2026"):
    print('--- AGGREGATOR VERSION 2.0 ACTIVE ---')
    # 1. Download/Unzip (Same as before)
    os.makedirs(target_dir, exist_ok=True)
    os.system(f"kaggle competitions download -c march-machine-learning-mania-2026 -p {target_dir} --unzip")

    # 2. Load Core Data
    teams = pd.read_csv(f"{target_dir}/MTeams.csv")
    results = pd.read_csv(f"{target_dir}/MRegularSeasonDetailedResults.csv")
    results = results[results['Season'] == 2026].copy()

    # 3. Helper: Calculate Advanced Stats per Game
    def get_stats(df, prefix='W'):
        opp = 'L' if prefix == 'W' else 'W'
        # Possession Formula: FGA - OR + TO + 0.475*FTA
        poss = df[f'{prefix}FGA'] - df[f'{prefix}OR'] + df[f'{prefix}TO'] + (0.475 * df[f'{prefix}FTA'])
        efg = (df[f'{prefix}FGM'] + 0.5 * df[f'{prefix}FGM3']) / df[f'{prefix}FGA']
        return poss, efg, df[f'{prefix}Score']

    # 4. Aggregating by Team
    team_stats = []
    for team_id in teams['TeamID'].unique():
        # Games where this team won
        wins = results[results['WTeamID'] == team_id]
        # Games where this team lost
        losses = results[results['LTeamID'] == team_id]
        
        if len(wins) + len(losses) == 0: continue

        # Calculate averages
        w_poss, w_efg, w_pts = get_stats(wins, 'W')
        l_poss, l_efg, l_pts = get_stats(losses, 'L')
        
        # Defensive eFG (Opponent's eFG)
        opp_w_efg = (wins['LFGM'] + 0.5 * wins['LFGM3']) / wins['LFGA']
        opp_l_efg = (losses['WFGM'] + 0.5 * losses['WFGM3']) / losses['WFGA']

        total_games = len(wins) + len(losses)
        avg_efg_o = (w_efg.sum() + l_efg.sum()) / total_games
        avg_efg_d = (opp_w_efg.sum() + opp_l_efg.sum()) / total_games
        
        # Simple AdjEM calculation (Points per Possession Diff)
        total_pts = w_pts.sum() + losses['LScore'].sum()
        opp_pts = wins['LScore'].sum() + losses['WScore'].sum()
        total_poss = w_poss.sum() + l_poss.sum()
        
        adjem = (total_pts - opp_pts) / (total_poss / 100)
        
        # WAB Proxy: Wins - (Total Games * 0.5) - Simple baseline
        wab = len(wins) - (total_games * 0.5)

        team_stats.append({
            "TeamID": team_id,
            "Team": teams[teams['TeamID'] == team_id]['TeamName'].values[0],
            "Season": 2026,
            "AdjEM": round(adjem, 2),
            "EFG_O": round(avg_efg_o, 4),
            "EFG_D": round(avg_efg_d, 4),
            "WAB": round(wab, 2),
            "AdjOE": round((total_pts / total_poss) * 100, 2),
            "AdjDE": round((opp_pts / total_poss) * 100, 2)
        })

    # 5. Save in the format main.py expects
    final_df = pd.DataFrame(team_stats)
    final_df.to_csv("ncaa_2026.csv", index=False)
    print(f"✅ Created team-level ncaa_2026.csv for {len(final_df)} teams.")

update_kaggle_data_2026()