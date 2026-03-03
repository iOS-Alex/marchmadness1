"""
Dash + Plotly interactive dashboard for head-to-head simulations.

- Exposes a web UI at http://localhost:8050/
- Assumes the FastAPI app in main.py is already running on http://localhost:8000
- Uses /predict so all current model logic (AdjEM weights, defensive eFG%, Experience, penalties) is honored.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

import dash
from dash import Dash, Input, Output, dcc, html
import plotly.express as px
import pandas as pd
import requests


API_URL = "http://localhost:8000/predict"
DATA_2026_PATH = Path("ncaa_2026.csv")
N_SIMULATIONS = 10_000


def load_team_list(path: Path = DATA_2026_PATH) -> List[str]:
    if not path.is_file():
        raise SystemExit(f"{path} not found. Run get_data.py --enrich-2026 first.")
    df = pd.read_csv(path)
    if "Team" not in df.columns:
        raise SystemExit(f"'Team' column not found in {path}, got: {list(df.columns)}")
    teams = sorted(df["Team"].astype(str).unique())
    return teams


teams = load_team_list()

app: Dash = dash.Dash(__name__, title="March Madness Dashboard")

app.layout = html.Div(
    style={
        "backgroundColor": "#0d1117",
        "color": "#e6edf3",
        "minHeight": "100vh",
        "fontFamily": "Inter, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "padding": "1.5rem",
    },
    children=[
        html.H1(
            "March Madness Analytics Dashboard",
            style={"color": "#f97316", "marginBottom": "0.5rem"},
        ),
        html.P(
            "Select two teams to simulate 10,000 head-to-head games using the live model.",
            style={"color": "#8b949e", "marginBottom": "1.5rem"},
        ),
        html.Div(
            style={"display": "flex", "gap": "1rem", "flexWrap": "wrap", "marginBottom": "1.5rem"},
            children=[
                html.Div(
                    style={"minWidth": "240px", "flex": "1"},
                    children=[
                        html.Label("Team A", style={"fontSize": "0.85rem", "color": "#8b949e"}),
                        dcc.Dropdown(
                            id="team-a-dropdown",
                            options=[{"label": t, "value": t} for t in teams],
                            placeholder="Select Team A…",
                            style={"backgroundColor": "#0d1117", "color": "#0d1117"},
                        ),
                    ],
                ),
                html.Div(
                    style={"minWidth": "240px", "flex": "1"},
                    children=[
                        html.Label("Team B", style={"fontSize": "0.85rem", "color": "#8b949e"}),
                        dcc.Dropdown(
                            id="team-b-dropdown",
                            options=[{"label": t, "value": t} for t in teams],
                            placeholder="Select Team B…",
                            style={"backgroundColor": "#0d1117", "color": "#0d1117"},
                        ),
                    ],
                ),
            ],
        ),
        dcc.Graph(
            id="win-distribution",
            style={"backgroundColor": "#0d1117"},
        ),
        html.Div(
            id="coef-comparison",
            style={"marginTop": "1.5rem"},
        ),
    ],
)


def simulate_head_to_head(team_a: str, team_b: str) -> dict:
    """Call /predict once and then run 10,000 Bernoulli draws based on the win probability."""
    r = requests.post(API_URL, json={"team_a": team_a, "team_b": team_b}, timeout=10)
    r.raise_for_status()
    data = r.json()
    p_a = float(data["team_a"]["win_probability"])
    p_a = max(0.0, min(1.0, p_a))
    rng = random.Random(42)
    wins_a = 0
    for _ in range(N_SIMULATIONS):
        if rng.random() < p_a:
            wins_a += 1
    wins_b = N_SIMULATIONS - wins_a
    data["sim_wins_a"] = wins_a
    data["sim_wins_b"] = wins_b
    return data


def build_coef_table(team_a: str, team_b: str, data: dict) -> html.Div:
    """Build a simple coefficient comparison table for the two teams."""
    coef_a = data.get("coefficients_a") or {}
    coef_b = data.get("coefficients_b") or {}

    def fmt_with_fallback(value, is_avg: bool | None, is_pct: bool = False) -> str:
        if value is None:
            return "—"
        base = f"{value:.1f}%" if is_pct else str(value)
        if is_avg:
            return f"{base} (Average Fallback)"
        return base

    rows = [
        (
            "AdjEM",
            fmt_with_fallback(coef_a.get("AdjEM"), False),
            fmt_with_fallback(coef_b.get("AdjEM"), False),
        ),
        (
            "eFG% Off",
            fmt_with_fallback(coef_a.get("EFG_O"), coef_a.get("EFG_O_is_avg"), is_pct=True),
            fmt_with_fallback(coef_b.get("EFG_O"), coef_b.get("EFG_O_is_avg"), is_pct=True),
        ),
        (
            "eFG% Def",
            fmt_with_fallback(coef_a.get("EFG_D"), coef_a.get("EFG_D_is_avg"), is_pct=True),
            fmt_with_fallback(coef_b.get("EFG_D"), coef_b.get("EFG_D_is_avg"), is_pct=True),
        ),
        (
            "WAB",
            fmt_with_fallback(coef_a.get("WAB"), False),
            fmt_with_fallback(coef_b.get("WAB"), False),
        ),
        (
            "Experience",
            fmt_with_fallback(coef_a.get("Experience"), coef_a.get("Experience_is_avg"), is_pct=True),
            fmt_with_fallback(coef_b.get("Experience"), coef_b.get("Experience_is_avg"), is_pct=True),
        ),
    ]

    table = html.Table(
        style={
            "width": "100%",
            "borderCollapse": "collapse",
            "fontSize": "0.9rem",
            "marginTop": "0.5rem",
        },
        children=[
            html.Thead(
                html.Tr(
                    [
                        html.Th("Stat", style={"borderBottom": "1px solid #30363d", "textAlign": "left"}),
                        html.Th(team_a or "Team A", style={"borderBottom": "1px solid #30363d", "textAlign": "right"}),
                        html.Th(team_b or "Team B", style={"borderBottom": "1px solid #30363d", "textAlign": "right"}),
                    ]
                )
            ),
            html.Tbody(
                [
                    html.Tr(
                        [
                            html.Td(stat, style={"padding": "0.25rem 0.25rem"}),
                            html.Td(a_val, style={"padding": "0.25rem 0.25rem", "textAlign": "right"}),
                            html.Td(b_val, style={"padding": "0.25rem 0.25rem", "textAlign": "right"}),
                        ]
                    )
                    for (stat, a_val, b_val) in rows
                ]
            ),
        ],
    )

    return html.Div(
        children=[
            html.H3("Coefficient Comparison", style={"fontSize": "0.95rem", "color": "#8b949e"}),
            table,
            html.P(
                data.get("model_summary") or "",
                style={
                    "marginTop": "0.75rem",
                    "padding": "0.5rem 0.75rem",
                    "borderLeft": "3px solid #f97316",
                    "backgroundColor": "#161b22",
                    "fontSize": "0.9rem",
                },
            ),
        ]
    )


@app.callback(
    Output("win-distribution", "figure"),
    Output("coef-comparison", "children"),
    Input("team-a-dropdown", "value"),
    Input("team-b-dropdown", "value"),
)
def update_dashboard(team_a: str | None, team_b: str | None):
    if not team_a or not team_b or team_a == team_b:
        fig = px.bar(
            x=[],
            y=[],
            title="Select two different teams to run simulations",
        )
        fig.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font_color="#e6edf3",
        )
        return fig, html.Div(
            "Pick two different teams from the dropdowns above.",
            style={"color": "#8b949e", "marginTop": "0.5rem"},
        )

    try:
        data = simulate_head_to_head(team_a, team_b)
    except Exception as exc:
        fig = px.bar(
            x=[],
            y=[],
            title=f"Error calling /predict: {exc}",
        )
        fig.update_layout(
            paper_bgcolor="#0d1117",
            plot_bgcolor="#0d1117",
            font_color="#e6edf3",
        )
        return fig, html.Div(
            f"Error calling /predict: {exc}",
            style={"color": "#f97316", "marginTop": "0.5rem"},
        )

    wins_a = data["sim_wins_a"]
    wins_b = data["sim_wins_b"]
    df_plot = pd.DataFrame(
        {
            "Team": [team_a, team_b],
            "Simulated Wins": [wins_a, wins_b],
        }
    )
    fig = px.bar(
        df_plot,
        x="Team",
        y="Simulated Wins",
        text="Simulated Wins",
        title=f"{N_SIMULATIONS:,} simulated games",
        color="Team",
        # White for Team A, gray for Team B
        color_discrete_sequence=["#ffffff", "#8b949e"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="#e6edf3",
        yaxis_title="Number of wins in simulation",
    )

    coef_div = build_coef_table(team_a, team_b, data)
    return fig, coef_div


if __name__ == "__main__":
    # By default Dash runs on http://127.0.0.1:8050
    app.run(debug=True)

