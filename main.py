"""
FastAPI app for NCAA March Madness win probability.
Automated data sync and retraining every 6 hours; /predict by team names; /status for last sync.
"""
import os
import joblib
import pandas as pd
import requests
from io import StringIO
from pathlib import Path
from datetime import datetime, timezone
import math
from contextlib import asynccontextmanager
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MODEL_PATH = os.environ.get("MODEL_PATH", "march_madness.model")
SCALER_PATH = os.environ.get("SCALER_PATH", "scaler.joblib")
LIVE_MODEL_PATH = os.environ.get("LIVE_MODEL_PATH", "march_madness_live.model")
DATA_PATH = os.environ.get("DATA_PATH", "ncaa_data.csv")
DATA_2026_PATH = os.environ.get("DATA_2026_PATH", "ncaa_2026.csv")
# 2026_team_results.csv has adjoe, adjde, WAB but no EFG% / EFGD%. trank.php?year=2026 has them but may return HTML (bot block).
BART_2026_URL = "https://barttorvik.com/2026_team_results.csv"
BART_TRANK_2026_URL = "https://barttorvik.com/trank.php?year=2026&sort=&top=0&conlimit=All&csv=1"
CURRENT_SEASON = int(os.environ.get("CURRENT_SEASON", "2026"))
BASE_DIR = Path(__file__).resolve().parent

FEATURE_COLS = ["AdjEM", "EFG_O", "EFG_D", "WAB"]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

_artifacts = None
_scaler = None
_teams_cache = None
_teams_2026: list[dict] = []  # roster for name lookup in /predict
_last_sync: datetime | None = None
_scheduler: AsyncIOScheduler | None = None

# Matchup adjustment weights (applied after base model probabilities)
# - AdjEM: higher is better and should always move odds in that direction.
# - WAB: higher is better (bubble strength).
# - Defensive eFG% is "opponent eFG% allowed": LOWER is better, so its effect must be negative.
# - Experience is "Elite %" from sos_data.txt: a 20+ point gap should noticeably move win odds.
ADJEM_LOGODDS_WEIGHT = float(os.environ.get("ADJEM_LOGODDS_WEIGHT", "0.04"))
WAB_LOGODDS_WEIGHT = float(os.environ.get("WAB_LOGODDS_WEIGHT", "0.12"))
DEF_EFG_LOGODDS_WEIGHT = float(os.environ.get("DEF_EFG_LOGODDS_WEIGHT", "0.02"))
# Veteran Guard Play: +15% vs prior default.
EXPERIENCE_LOGODDS_WEIGHT = float(os.environ.get("EXPERIENCE_LOGODDS_WEIGHT", "0.0575"))
# Tempo Friction boost increased from 0.05 -> 0.08.
TEMPO_LOGODDS_WEIGHT = float(os.environ.get("TEMPO_LOGODDS_WEIGHT", "0.08"))
# Offensive eFG%: quality shooting (offense). Used for "eFG ceiling" logic and late-round balancing.
OFF_EFG_LOGODDS_WEIGHT = float(os.environ.get("OFF_EFG_LOGODDS_WEIGHT", "0.016"))
TO_PRESSURE_LOGODDS_WEIGHT = float(os.environ.get("TO_PRESSURE_LOGODDS_WEIGHT", "0.18"))
ELITE_TOVM_MIN = float(os.environ.get("ELITE_TOVM_MIN", "3.0"))
WEAK_TOR_MIN = float(os.environ.get("WEAK_TOR_MIN", "0.20"))
FRAUD_ADJEM_MIN = float(os.environ.get("FRAUD_ADJEM_MIN", "18.0"))
FRAUD_WAB_MAX = float(os.environ.get("FRAUD_WAB_MAX", "0.0"))
FRAUD_LOGODDS_PENALTY = float(os.environ.get("FRAUD_LOGODDS_PENALTY", "0.10"))

# New: defense + experience "fraud" aggravator (bottom-25% defense + opponent experience edge).
FRAUD_BAD_DEF_EXP_ADV_MIN = float(os.environ.get("FRAUD_BAD_DEF_EXP_ADV_MIN", "5.0"))
FRAUD_BAD_DEF_LOGODDS_PENALTY = float(os.environ.get("FRAUD_BAD_DEF_LOGODDS_PENALTY", "0.08"))

# New: underseeded-momentum coefficient.
MOMENTUM_UNDERDOG_SEED_MIN = int(os.environ.get("MOMENTUM_UNDERDOG_SEED_MIN", "10"))
MOMENTUM_WAB_WITHIN = float(os.environ.get("MOMENTUM_WAB_WITHIN", "3.0"))
MOMENTUM_LOGODDS_BOOST = float(os.environ.get("MOMENTUM_LOGODDS_BOOST", "0.04"))

# New: probability softening via log-odds uncertainty.
SIM_NOISE_SIGMA = float(os.environ.get("SIM_NOISE_SIGMA", "0.25"))

# Logistic calibration: additional shrink on final log-odds to pull extremes toward the mean.
CALIBRATION_ALPHA = float(os.environ.get("CALIBRATION_ALPHA", "0.84"))

# Tournament "grit" rules
COMPOSURE_GAP_MIN = float(os.environ.get("COMPOSURE_GAP_MIN", "10.0"))
COMPOSURE_LOGODDS_BONUS = float(os.environ.get("COMPOSURE_LOGODDS_BONUS", "0.05"))
LATE_ROUND_MIN = int(os.environ.get("LATE_ROUND_MIN", "3"))  # Sweet 16+
LATE_ROUND_DEF_WEIGHT_MULT = float(os.environ.get("LATE_ROUND_DEF_WEIGHT_MULT", "1.3"))

# Paper Tiger penalty (seed-line peer WAB bottom half; feature-based).
PAPER_TIGER_LOGODDS_PENALTY = float(os.environ.get("PAPER_TIGER_LOGODDS_PENALTY", "0.08"))

# Defensive Identity boost (field-relative top defenses; feature-based).
DEF_IDENTITY_FIELD_RANK_MAX = int(os.environ.get("DEF_IDENTITY_FIELD_RANK_MAX", "10"))
DEF_IDENTITY_LOGODDS_BOOST = float(os.environ.get("DEF_IDENTITY_LOGODDS_BOOST", "0.12"))

# Consistency (standard deviation of scoring margin): lower is better.
CONSISTENCY_LOGODDS_WEIGHT = float(os.environ.get("CONSISTENCY_LOGODDS_WEIGHT", "0.03"))

# SoS-weighted AdjEM tweak (use WAB as a schedule-strength proxy).
SOS_ADJEM_WEIGHT = float(os.environ.get("SOS_ADJEM_WEIGHT", "0.02"))

# Fraudulent elite eFG ceiling: top-4 seed with low eFG% offense vs strong defense.
TOP_SEED_MAX = int(os.environ.get("TOP_SEED_MAX", "4"))
OFF_EFG_BELOW_MEDIAN_PENALTY_PCT = float(os.environ.get("OFF_EFG_BELOW_MEDIAN_PENALTY_PCT", "0.10"))
TOP_DEF_CUTOFF_RANK = int(os.environ.get("TOP_DEF_CUTOFF_RANK", "50"))

# League-average fallbacks (computed lazily when first needed)
LEAGUE_AVG_EFG_O: float | None = None
LEAGUE_AVG_EFG_D: float | None = None
LEAGUE_AVG_EXPERIENCE: float | None = None
LEAGUE_P75_EFG_D: float | None = None  # bottom-25% defense threshold (higher is worse)
LEAGUE_MED_EFG_O: float | None = None
LEAGUE_P25_ADJDE: float | None = None  # top-25% defenses threshold (lower is better)
LEAGUE_AVG_ADJDE: float | None = None

# Tempo data from 2026 team results (adjusted tempo "adjt")
TEAM_RESULTS_2026_PATH = BASE_DIR / "2026_team_results.csv"
_TEMPO_BY_TEAM: dict[str, float] | None = None
_TEMPO_SLOW_CUTOFF: float | None = None
_TEMPO_FAST_CUTOFF: float | None = None


def _ensure_model_loaded() -> None:
    """Ensure _artifacts and _scaler are loaded for direct function calls (e.g., offline backtests)."""
    global _artifacts, _scaler
    if _artifacts is not None and _scaler is not None:
        return
    if os.path.isfile(LIVE_MODEL_PATH) and os.path.isfile("scaler_live.joblib"):
        _artifacts = joblib.load(LIVE_MODEL_PATH)
        _scaler = joblib.load("scaler_live.joblib")
    else:
        _artifacts = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
    if _artifacts is not None:
        _initialize_2026_scaler(_artifacts)
    _load_teams_2026_for_predict()


def _ensure_league_averages() -> None:
    """Compute league-average eFG% Off/Def and Experience for fallbacks."""
    global LEAGUE_AVG_EFG_O, LEAGUE_AVG_EFG_D, LEAGUE_AVG_EXPERIENCE, LEAGUE_P75_EFG_D
    global LEAGUE_MED_EFG_O, LEAGUE_P25_ADJDE, LEAGUE_AVG_ADJDE
    if (
        LEAGUE_AVG_EFG_O is not None
        and LEAGUE_AVG_EFG_D is not None
        and LEAGUE_AVG_EXPERIENCE is not None
        and LEAGUE_P75_EFG_D is not None
    ):
        return

    # eFG averages from historical ncaa_data.csv (preferred) and ncaa_2026.csv if present.
    frames: list[pd.DataFrame] = []
    if os.path.isfile(DATA_PATH):
        try:
            frames.append(pd.read_csv(DATA_PATH))
        except Exception:
            pass
    if os.path.isfile(DATA_2026_PATH):
        try:
            frames.append(pd.read_csv(DATA_2026_PATH))
        except Exception:
            pass
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        if "EFG_O" in all_df.columns:
            s = pd.to_numeric(all_df["EFG_O"], errors="coerce")
            LEAGUE_AVG_EFG_O = float(s.mean(skipna=True))
            try:
                LEAGUE_MED_EFG_O = float(s.quantile(0.5))
            except Exception:
                LEAGUE_MED_EFG_O = None
        if "EFG_D" in all_df.columns:
            s = pd.to_numeric(all_df["EFG_D"], errors="coerce")
            LEAGUE_AVG_EFG_D = float(s.mean(skipna=True))
            try:
                LEAGUE_P75_EFG_D = float(s.quantile(0.75))
            except Exception:
                LEAGUE_P75_EFG_D = None
        if "AdjDE" in all_df.columns:
            s = pd.to_numeric(all_df["AdjDE"], errors="coerce")
            LEAGUE_AVG_ADJDE = float(s.mean(skipna=True))
            try:
                LEAGUE_P25_ADJDE = float(s.quantile(0.25))
            except Exception:
                LEAGUE_P25_ADJDE = None

    # Experience average from sos_data.txt (Elite %).
    if LEAGUE_AVG_EXPERIENCE is None:
        try:
            from sos_parser import get_sos_experience

            sos = get_sos_experience()
            if sos:
                vals = [v for v in sos.values() if isinstance(v, (int, float))]
                if vals:
                    LEAGUE_AVG_EXPERIENCE = float(sum(vals) / len(vals))
        except Exception:
            LEAGUE_AVG_EXPERIENCE = None
    if LEAGUE_P75_EFG_D is None:
        # If eFG_D distribution couldn't be computed, fall back to a soft threshold.
        LEAGUE_P75_EFG_D = (LEAGUE_AVG_EFG_D + 2.0) if LEAGUE_AVG_EFG_D is not None else None
    if LEAGUE_MED_EFG_O is None:
        LEAGUE_MED_EFG_O = LEAGUE_AVG_EFG_O
    if LEAGUE_P25_ADJDE is None:
        # Best-defenses proxy: 2 points better than average AdjDE if distribution missing.
        # (AdjDE is points allowed per 100 poss; lower is better.)
        LEAGUE_P25_ADJDE = (LEAGUE_AVG_ADJDE - 2.0) if LEAGUE_AVG_ADJDE is not None else None


def _ensure_tempo_2026() -> None:
    """Load adjusted tempo ('adjt') for 2026 teams and compute slow/fast thresholds."""
    global _TEMPO_BY_TEAM, _TEMPO_SLOW_CUTOFF, _TEMPO_FAST_CUTOFF
    if _TEMPO_BY_TEAM is not None and _TEMPO_SLOW_CUTOFF is not None and _TEMPO_FAST_CUTOFF is not None:
        return
    if not TEAM_RESULTS_2026_PATH.is_file():
        _TEMPO_BY_TEAM = {}
        _TEMPO_SLOW_CUTOFF = _TEMPO_FAST_CUTOFF = None
        return
    try:
        df = pd.read_csv(TEAM_RESULTS_2026_PATH)
    except Exception:
        _TEMPO_BY_TEAM = {}
        _TEMPO_SLOW_CUTOFF = _TEMPO_FAST_CUTOFF = None
        return
    cols = {c.strip().lower(): c for c in df.columns}
    team_col = cols.get("team")
    tempo_col = cols.get("adjt")
    if team_col is None or tempo_col is None:
        _TEMPO_BY_TEAM = {}
        _TEMPO_SLOW_CUTOFF = _TEMPO_FAST_CUTOFF = None
        return
    tempos = pd.to_numeric(df[tempo_col], errors="coerce")
    valid = df[~tempos.isna()]
    tempos = tempos[~tempos.isna()]
    if tempos.empty:
        _TEMPO_BY_TEAM = {}
        _TEMPO_SLOW_CUTOFF = _TEMPO_FAST_CUTOFF = None
        return
    _TEMPO_SLOW_CUTOFF = float(tempos.quantile(0.25))
    _TEMPO_FAST_CUTOFF = float(tempos.quantile(0.75))
    _TEMPO_BY_TEAM = {
        str(team): float(t)
        for team, t in zip(valid[team_col], tempos, strict=False)
    }


def _tempo_bucket(team_name: str) -> str | None:
    """Return 'slow', 'fast', or None for a 2026 team based on adjusted tempo quartiles."""
    if _TEMPO_BY_TEAM is None or _TEMPO_SLOW_CUTOFF is None or _TEMPO_FAST_CUTOFF is None:
        return None
    tempo = _TEMPO_BY_TEAM.get(team_name)
    if tempo is None:
        return None
    if tempo <= _TEMPO_SLOW_CUTOFF:
        return "slow"
    if tempo >= _TEMPO_FAST_CUTOFF:
        return "fast"
    return None


def _champion_prob_with_heuristic(prob: float, adjoe: float, adjde: float, season: int) -> float:
    """Apply 50% penalty if not in top 25 for both AdjOE and AdjDE that season."""
    if _artifacts is None:
        return prob
    thresholds = _artifacts.get("top25_thresholds") or {}
    t = thresholds.get(season)
    if t is None:
        return prob
    if adjoe >= t["adjoe_25"] and adjde <= t["adjde_25"]:
        return prob
    return prob * 0.5


def _is_penalized(adjoe: float, adjde: float, season: int) -> bool:
    """True if team would be penalized by Top-25 Efficiency Heuristic."""
    if _artifacts is None:
        return False
    thresholds = _artifacts.get("top25_thresholds") or {}
    t = thresholds.get(season)
    if t is None:
        return False
    return not (adjoe >= t["adjoe_25"] and adjde <= t["adjde_25"])


def _get_top25_thresholds(df: pd.DataFrame) -> dict:
    thresholds = {}
    for season, g in df.groupby("Season"):
        if len(g) < 25:
            continue
        adjoe_25 = g["AdjOE"].nlargest(25).iloc[-1]
        adjde_25 = g["AdjDE"].nsmallest(25).iloc[-1]
        thresholds[int(season)] = {"adjoe_25": float(adjoe_25), "adjde_25": float(adjde_25)}
    return thresholds


def _map_2026_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map BartTorvik 2026 CSV columns to our names; compute AdjEM and eFG% if missing.
    BartTorvik 2026 headers: "EFG%" (offense), "EFGD%" (defense)."""
    cols_lower = {c.strip().lower(): c for c in df.columns}

    def get(name: str, *aliases: str):
        for k in [name] + list(aliases):
            if k in cols_lower:
                return df[cols_lower[k]]
        return None

    def find_efg_column(offense: bool) -> pd.Series | None:
        """Match BartTorvik 2026 headers exactly: 'EFG%' (offense), 'EFGD%' (defense)."""
        target = "efg%" if offense else "efgd%"
        for c in df.columns:
            if c.strip().lower() == target:
                return pd.to_numeric(df[c], errors="coerce")
        return None

    out = pd.DataFrame()
    team_col = get("team", "teamname", "name")
    if team_col is not None:
        out["Team"] = team_col
    else:
        out["Team"] = [f"Team_{i}" for i in range(len(df))]
    for dst, keys in [
        ("AdjOE", ["adjoe", "adj o", "adjo", "adj_o"]),
        ("AdjDE", ["adjde", "adj d", "adjd", "adj_d"]),
        ("WAB", ["wab"]),
        ("EFG_O", ["efg%", "efg_o", "efg o", "efgo", "efg%o", "efg%_o", "efg% o"]),
        ("EFG_D", ["efgd%", "efg_d", "efg d", "efgd", "efg%d", "efg%_d", "efg% d"]),
    ]:
        col = None
        if dst == "EFG_O":
            col = find_efg_column(offense=True)
        elif dst == "EFG_D":
            col = find_efg_column(offense=False)
        if col is None:
            for k in keys:
                if k in cols_lower:
                    col = df[cols_lower[k]]
                    break
        if col is not None:
            out[dst] = pd.to_numeric(col, errors="coerce")
        else:
            # Use league-average eFG% where possible instead of a hard-coded 50.0 placeholder.
            _ensure_league_averages()
            if dst == "EFG_O" and LEAGUE_AVG_EFG_O is not None:
                out[dst] = LEAGUE_AVG_EFG_O
            elif dst == "EFG_D" and LEAGUE_AVG_EFG_D is not None:
                out[dst] = LEAGUE_AVG_EFG_D
            else:
                out[dst] = 50.0  # last-resort placeholder when no averages are available
    if "AdjOE" in out.columns and "AdjDE" in out.columns:
        out["AdjEM"] = out["AdjOE"].astype(float) - out["AdjDE"].astype(float)
    else:
        out["AdjEM"] = 0.0
    out["Season"] = CURRENT_SEASON
    out["is_champion"] = 0  # 2026 not decided yet
    return out.dropna(subset=FEATURE_COLS, how="all")


def _initialize_2026_scaler(art: dict) -> None:
    """Ensure season_scalers[2026] is populated from ncaa_2026.csv."""
    if not os.path.isfile(DATA_2026_PATH):
        return
    try:
        df6 = pd.read_csv(DATA_2026_PATH)
    except Exception:
        return
    if not all(c in df6.columns for c in FEATURE_COLS):
        return
    sub = df6[FEATURE_COLS].astype(float)
    means = sub.mean(axis=0).to_numpy().tolist()
    stds = sub.std(axis=0, ddof=0).replace(0.0, 1.0).to_numpy().tolist()
    season_scalers = art.get("season_scalers") or {}
    season_scalers[int(2026)] = {"mean": means, "std": stds}
    art["season_scalers"] = season_scalers


def update_model_data() -> None:
    """Scrape 2026 data (team_results + Four Factors eFG% enrichment), retrain model, save live model and 2026 roster."""
    global _artifacts, _scaler, _teams_2026, _last_sync, _teams_cache
    from get_data import get_2026_enriched

    session = requests.Session()
    df_2026 = get_2026_enriched(session)
    if df_2026 is None:
        # Fallback: fetch base only and map (eFG will be 50.0 placeholder)
        for url in (BART_2026_URL, BART_TRANK_2026_URL):
            try:
                resp = session.get(url, headers=HEADERS, timeout=30)
                resp.raise_for_status()
                text = resp.text.strip()
                if "Verifying" in text or text.startswith("<"):
                    continue
                df_2026 = pd.read_csv(StringIO(text))
                df_2026 = _map_2026_columns(df_2026)
                break
            except Exception:
                continue
    if df_2026 is None or df_2026.empty or len(df_2026) < 10:
        return
    # Combine with historical for training (so we have is_champion labels),
    # but train ONLY on history (no 2026 results; 2025 is last labeled season).
    needed = ["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE", "is_champion"]
    if os.path.isfile(DATA_PATH):
        hist = pd.read_csv(DATA_PATH)
        if all(c in hist.columns for c in needed):
            hist = hist[needed].dropna(subset=FEATURE_COLS)
        else:
            hist = pd.DataFrame(columns=needed)
    else:
        hist = pd.DataFrame(columns=needed)

    # Restrict training to seasons 2014–2025 (no 2026 leakage).
    if not hist.empty:
        hist = hist[(hist["Season"] >= 2014) & (hist["Season"] <= 2025)].copy()

    if hist.empty:
        return

    # Per-season z-scoring: for each season, normalize AdjEM/EFG_O/EFG_D/WAB
    # using that season's own pre-tournament mean and std.
    feature_means: dict[int, list[float]] = {}
    feature_stds: dict[int, list[float]] = {}
    X = hist[FEATURE_COLS].astype(float).copy()
    seasons = hist["Season"].astype(int)
    X_z = X.to_numpy().copy()
    for season, idx in hist.groupby("Season").groups.items():
        idx_list = list(idx)
        sub = X.iloc[idx_list]
        means = sub.mean(axis=0).to_numpy()
        stds = sub.std(axis=0, ddof=0).replace(0.0, 1.0).to_numpy()
        feature_means[int(season)] = means.tolist()
        feature_stds[int(season)] = stds.tolist()
        X_z[idx_list, :] = (X_z[idx_list, :] - means) / stds

    y = hist["is_champion"].astype(int).to_numpy()
    scaler = StandardScaler()  # kept for backwards-compatibility; not used in /predict
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_z, y)
    thresholds = _get_top25_thresholds(hist)
    artifacts = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "top25_thresholds": thresholds,
        # Per-season scaling parameters, including 2025 if present in DATA_PATH.
        "season_scalers": {
            int(season): {
                "mean": feature_means.get(int(season)),
                "std": feature_stds.get(int(season)),
            }
            for season in sorted(set(hist["Season"].astype(int)))
        },
    }

    _initialize_2026_scaler(artifacts)
    joblib.dump(artifacts, LIVE_MODEL_PATH)
    joblib.dump(scaler, "scaler_live.joblib")
    df_2026.to_csv(DATA_2026_PATH, index=False)
    _artifacts = artifacts
    _scaler = scaler
    _teams_2026 = df_2026[["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE"]].to_dict(orient="records")
    _teams_cache = None  # force /teams to reload from file or 2026
    _last_sync = datetime.now(timezone.utc)


def _load_teams_2026_for_predict() -> list[dict]:
    """Teams from live 2026 data for name lookup in /predict."""
    global _teams_2026
    if _teams_2026:
        return _teams_2026
    if os.path.isfile(DATA_2026_PATH):
        df = pd.read_csv(DATA_2026_PATH)
        cols = ["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE"]
        if all(c in df.columns for c in cols):
            _teams_2026 = df[cols].to_dict(orient="records")
            return _teams_2026
    return []


def _lookup_team_by_name(name: str) -> dict | None:
    """Case-insensitive lookup; strip whitespace."""
    name = (name or "").strip()
    if not name:
        return None
    for t in _load_teams_2026_for_predict():
        if (t.get("Team") or "").strip().lower() == name.lower():
            return t
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _artifacts, _scaler, _scheduler
    # Load latest model: live if present, else baseline
    if os.path.isfile(LIVE_MODEL_PATH) and os.path.isfile("scaler_live.joblib"):
        _artifacts = joblib.load(LIVE_MODEL_PATH)
        _scaler = joblib.load("scaler_live.joblib")
    else:
        _artifacts = joblib.load(MODEL_PATH)
        _scaler = joblib.load(SCALER_PATH)
    # Ensure 2026 scaler is always current with ncaa_2026.csv even when using a pre-trained model.
    if _artifacts is not None:
        _initialize_2026_scaler(_artifacts)
    _load_teams_2026_for_predict()
    _scheduler = AsyncIOScheduler()
    _scheduler.add_job(update_model_data, "interval", hours=6, id="sync")
    _scheduler.start()
    # Run first sync in background so server starts immediately
    import asyncio
    asyncio.get_running_loop().run_in_executor(None, update_model_data)
    yield
    if _scheduler:
        _scheduler.shutdown(wait=False)
    _artifacts = _scaler = _scheduler = None


app = FastAPI(title="March Madness Predictor", lifespan=lifespan)


class TeamInput(BaseModel):
    AdjEM: float
    EFG_O: float
    EFG_D: float
    WAB: float
    AdjOE: float
    AdjDE: float
    Season: int
    name: str | None = None
    Seed: int | None = None  # optional (used for 'momentum' underseeding boost)
    Round: int | None = None  # optional: 1=R64,2=R32,3=S16,4=E8,5=F4,6=Title
    WAB_Trend: float | None = None  # optional: negative indicates recent slump
    DefRank: int | None = None  # optional: season-wide defensive rank (1=best)
    FieldDefRank: int | None = None  # optional: defensive rank within the 64-team field (1=best)
    SeedLineWABMedian: float | None = None  # optional: median WAB among teams with same seed in current field
    MarginSD: float | None = None  # optional: standard deviation of scoring margin (lower = more consistent)
    # Optional play-style inputs (used when provided, e.g. for historical backtests)
    TempoBucket: str | None = None  # 'slow' | 'fast' | None
    TOVM: float | None = None  # turnover margin per game (opp TO - own TO)
    TOR: float | None = None  # turnover rate (own TO / possessions), approx 0.15-0.25


class PredictRequest(BaseModel):
    """Team A and B: either names (str) or full stats (TeamInput)."""
    team_a: str | TeamInput
    team_b: str | TeamInput


class TeamProbability(BaseModel):
    name: str | None
    win_probability: float
    champion_probability: float


class TeamCoefficients(BaseModel):
    """Key coefficients for Coefficient Comparison table."""
    AdjEM: float
    EFG_O: float  # eFG% Offense
    EFG_D: float  # eFG% Defense
    WAB: float
    Experience: float | None = None  # optional; show as — if null
    # Flags to indicate league-average fallbacks (so UI can label 'Average (Fallback)').
    EFG_O_is_avg: bool = False
    EFG_D_is_avg: bool = False
    Experience_is_avg: bool = False


class PredictResponse(BaseModel):
    team_a: TeamProbability
    team_b: TeamProbability
    coefficients_a: TeamCoefficients | None = None
    coefficients_b: TeamCoefficients | None = None
    penalized_a: bool = False
    penalized_b: bool = False
    model_summary: str | None = None


def predict_matchup(team_a: dict, team_b: dict, round_num: int | None = None) -> tuple[float, float, PredictResponse]:
    """
    Library-style helper for offline/backtest usage.
    Accepts raw dict payloads for team_a and team_b (TeamInput shape) and an optional round number.
    Returns (P(team_a), P(team_b), full PredictResponse).
    """
    if round_num is not None:
        team_a = dict(team_a)
        team_b = dict(team_b)
        team_a.setdefault("Round", round_num)
        team_b.setdefault("Round", round_num)
    req = PredictRequest(team_a=team_a, team_b=team_b)
    resp = predict(req)
    return resp.team_a.win_probability, resp.team_b.win_probability, resp


def _load_teams():
    """Dropdown: prefer 2026 from ncaa_2026.csv, else ncaa_data.csv latest season."""
    global _teams_cache
    if _teams_cache is not None:
        return _teams_cache
    if os.path.isfile(DATA_2026_PATH):
        df = pd.read_csv(DATA_2026_PATH)
        cols = ["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE"]
        if all(c in df.columns for c in cols):
            _teams_cache = df[cols].drop_duplicates(subset=["Team"]).to_dict(orient="records")
            return _teams_cache
    if os.path.isfile(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        cols = ["Team", "Season", "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE"]
        if all(c in df.columns for c in cols):
            df = df.dropna(subset=cols)
            max_season = int(df["Season"].max())
            season = CURRENT_SEASON if (df["Season"] == CURRENT_SEASON).any() else max_season
            df = df[df["Season"] == season].drop_duplicates(subset=["Team", "Season"])
            _teams_cache = df.to_dict(orient="records")
            return _teams_cache
    _teams_cache = []
    return _teams_cache


@app.get("/")
async def index():
    html_path = BASE_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path, media_type="text/html")
    return HTMLResponse("<h1>March Madness Predictor</h1><p>index.html not found.</p>", status_code=404)


@app.get("/bracket")
async def bracket_page():
    """Serve the 64-team bracket page."""
    path = BASE_DIR / "bracket.html"
    if path.exists():
        return FileResponse(path, media_type="text/html")
    return HTMLResponse("<h1>Bracket</h1><p>bracket.html not found.</p>", status_code=404)


# Standard bracket order: (seed1, seed2) for each of 8 games in round 1 (1v16, 8v9, 4v13, 5v12, 2v15, 7v10, 3v14, 6v11). 0-indexed.
BRACKET_R64_PAIRS = [(0, 15), (7, 8), (3, 12), (4, 11), (1, 14), (6, 9), (2, 13), (5, 10)]


@app.get("/bracket_seeds")
def bracket_seeds():
    """Return 64 teams in 4 regions (East, West, Midwest, South), 16 per region, seed order.
    Round-1 matchup order follows standard bracket (1v16, 8v9, etc.)."""
    teams = _load_teams()
    sorted_teams = sorted(teams, key=lambda t: float(t.get("WAB", 0) or 0), reverse=True)
    padded = [t["Team"] for t in sorted_teams[:64]]
    while len(padded) < 64:
        padded.append("TBD")
    regions = ["East", "West", "Midwest", "South"]
    out = {}
    games_r64 = []  # list of { region, team1, team2 } for each of 32 games
    for i, region in enumerate(regions):
        region_teams = padded[i * 16 : (i + 1) * 16]
        out[region] = region_teams
        for (idx_a, idx_b) in BRACKET_R64_PAIRS:
            games_r64.append({"region": region, "team1": region_teams[idx_a], "team2": region_teams[idx_b]})
    return {"regions": out, "games_r64": games_r64}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _artifacts is not None}


@app.get("/status")
def status():
    """Timestamp of last successful data sync."""
    return {"last_sync": _last_sync.isoformat() if _last_sync is not None else None}


@app.get("/teams")
def list_teams():
    teams = _load_teams()
    season = teams[0]["Season"] if teams else None
    return {"teams": teams, "season": season}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict by team names (team_a, team_b strings) or by full stats (team_a/team_b objects)."""
    _ensure_model_loaded()
    if _artifacts is None or _scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    model = _artifacts["model"]
    feature_cols = _artifacts["feature_cols"]
    season_scalers: dict[int, dict] = _artifacts.get("season_scalers") or {}

    def _scale_features_for_season(vals: list[float], season: int) -> list[float]:
        """Z-score features using that season's mean/std if available; otherwise fall back to raw."""
        sc = season_scalers.get(int(season))
        if not sc or not sc.get("mean") or not sc.get("std"):
            return [float(v) for v in vals]
        means = sc["mean"]
        stds = sc["std"]
        out: list[float] = []
        for v, m, s in zip(vals, means, stds, strict=False):
            s_eff = s or 1.0
            out.append((float(v) - float(m)) / float(s_eff))
        return out

    # Accept either names (str) or full stats (TeamInput)
    try:
        by_name = isinstance(req.team_a, str) and isinstance(req.team_b, str)
    except Exception:
        by_name = False
    if by_name:
        ta = _lookup_team_by_name(req.team_a)
        tb = _lookup_team_by_name(req.team_b)
        if ta is None:
            raise HTTPException(status_code=404, detail=f"Team not found: {req.team_a}")
        if tb is None:
            raise HTTPException(status_code=404, detail=f"Team not found: {req.team_b}")
        name_a, name_b = ta["Team"], tb["Team"]
        season_a = int(ta.get("Season", CURRENT_SEASON))
        season_b = int(tb.get("Season", CURRENT_SEASON))
        X_a = [_scale_features_for_season([ta[c] for c in feature_cols], season_a)]
        X_b = [_scale_features_for_season([tb[c] for c in feature_cols], season_b)]
        adjoe_a, adjde_a = float(ta["AdjOE"]), float(ta["AdjDE"])
        adjoe_b, adjde_b = float(tb["AdjOE"]), float(tb["AdjDE"])
        adjem_a = float(ta["AdjEM"])
        adjem_b = float(tb["AdjEM"])
        efgo_a_raw = float(ta["EFG_O"])
        efgd_a_raw = float(ta["EFG_D"])
        efgo_b_raw = float(tb["EFG_O"])
        efgd_b_raw = float(tb["EFG_D"])
        wab_a = float(ta["WAB"])
        wab_b = float(tb["WAB"])
        tempo_bucket_a = None
        tempo_bucket_b = None
        tovm_a = None
        tovm_b = None
        tor_a = None
        tor_b = None
        seed_a = None
        seed_b = None
        rnd_a = None
        rnd_b = None
        wab_trend_a = None
        wab_trend_b = None
        def_rank_a = None
        def_rank_b = None
        field_def_rank_a = None
        field_def_rank_b = None
        seedline_wab_med_a = None
        seedline_wab_med_b = None
        margin_sd_a = None
        margin_sd_b = None
    else:
        # Legacy: full stats
        ta_obj, tb_obj = req.team_a, req.team_b
        name_a, name_b = ta_obj.name, tb_obj.name
        season_a, season_b = ta_obj.Season, tb_obj.Season
        X_a = [_scale_features_for_season([getattr(ta_obj, c) for c in feature_cols], season_a)]
        X_b = [_scale_features_for_season([getattr(tb_obj, c) for c in feature_cols], season_b)]
        adjoe_a, adjde_a = ta_obj.AdjOE, ta_obj.AdjDE
        adjoe_b, adjde_b = tb_obj.AdjOE, tb_obj.AdjDE
        adjem_a = float(ta_obj.AdjEM)
        adjem_b = float(tb_obj.AdjEM)
        efgo_a_raw = float(ta_obj.EFG_O)
        efgd_a_raw = float(ta_obj.EFG_D)
        efgo_b_raw = float(tb_obj.EFG_O)
        efgd_b_raw = float(tb_obj.EFG_D)
        wab_a = float(ta_obj.WAB)
        wab_b = float(tb_obj.WAB)
        seed_a = ta_obj.Seed
        seed_b = tb_obj.Seed
        rnd_a = ta_obj.Round
        rnd_b = tb_obj.Round
        wab_trend_a = ta_obj.WAB_Trend
        wab_trend_b = tb_obj.WAB_Trend
        def_rank_a = ta_obj.DefRank
        def_rank_b = tb_obj.DefRank
        field_def_rank_a = ta_obj.FieldDefRank
        field_def_rank_b = tb_obj.FieldDefRank
        seedline_wab_med_a = ta_obj.SeedLineWABMedian
        seedline_wab_med_b = tb_obj.SeedLineWABMedian
        margin_sd_a = ta_obj.MarginSD
        margin_sd_b = tb_obj.MarginSD
        tempo_bucket_a = ta_obj.TempoBucket
        tempo_bucket_b = tb_obj.TempoBucket
        tovm_a = ta_obj.TOVM
        tovm_b = tb_obj.TOVM
        tor_a = ta_obj.TOR
        tor_b = tb_obj.TOR
    # Choose round from provided team objects if present; else None.
    round_num = None
    if rnd_a is not None and rnd_b is not None:
        try:
            round_num = int(min(rnd_a, rnd_b))
        except Exception:
            round_num = None

    prob_a = float(model.predict_proba(X_a)[0, 1])
    prob_b = float(model.predict_proba(X_b)[0, 1])

    # Gate the "Elite Efficiency penalty" by absolute AdjEM: only teams below 13.0 AdjEM can be penalized.
    # Within that group, we still reuse the historical top-25 AdjOE/AdjDE heuristic.
    def _prob_with_penalty_gate(prob: float, adjoe: float, adjde: float, adjem: float, season: int) -> float:
        if _artifacts is None:
            return prob
        # Hard gate: no penalty for teams at or above 13.0 AdjEM.
        if adjem >= 13.0:
            return prob
        return _champion_prob_with_heuristic(prob, adjoe, adjde, season)

    prob_a_adj = _prob_with_penalty_gate(prob_a, adjoe_a, adjde_a, adjem_a, season_a)
    prob_b_adj = _prob_with_penalty_gate(prob_b, adjoe_b, adjde_b, adjem_b, season_b)
    total = prob_a_adj + prob_b_adj or 1.0
    win_a = prob_a_adj / total
    win_b = prob_b_adj / total

    # League-average fallbacks for EFG and Experience (e.g. when 2026_rpm / Four Factors are missing).
    _ensure_league_averages()

    def _normalize_stat(value: float, avg: float | None, placeholder: float | None = None) -> tuple[float, bool]:
        """Normalize a numeric stat, replacing NaN or placeholder with league average when available."""
        v = float(value)
        is_avg = False
        if math.isnan(v) or (placeholder is not None and v == placeholder):
            if avg is not None:
                v = float(avg)
            is_avg = True
        return v, is_avg

    # Normalize eFG% Off / Def, treating 50.0 as an 'unknown' sentinel from earlier pipelines.
    efgo_a, efgo_a_is_avg = _normalize_stat(efgo_a_raw, LEAGUE_AVG_EFG_O, placeholder=50.0)
    efgd_a, efgd_a_is_avg = _normalize_stat(efgd_a_raw, LEAGUE_AVG_EFG_D, placeholder=50.0)
    efgo_b, efgo_b_is_avg = _normalize_stat(efgo_b_raw, LEAGUE_AVG_EFG_O, placeholder=50.0)
    efgd_b, efgd_b_is_avg = _normalize_stat(efgd_b_raw, LEAGUE_AVG_EFG_D, placeholder=50.0)

    # Coefficient Comparison: live stats; Experience from SOS Elite % (sos_data.txt) with fuzzy matching
    from sos_parser import get_experience_for_team
    exp_a_raw = get_experience_for_team(name_a) if name_a else None
    exp_b_raw = get_experience_for_team(name_b) if name_b else None

    def _normalize_experience(exp: float | None) -> tuple[float | None, bool]:
        if exp is None:
            if LEAGUE_AVG_EXPERIENCE is not None:
                return float(LEAGUE_AVG_EXPERIENCE), True
            return None, False
        return float(exp), False

    exp_a, exp_a_is_avg = _normalize_experience(exp_a_raw)
    exp_b, exp_b_is_avg = _normalize_experience(exp_b_raw)

    # Build coefficients for comparison table, carrying through fallback flags so UI can label them.
    coef_a = TeamCoefficients(
        AdjEM=round(adjem_a, 2),
        EFG_O=round(efgo_a, 1),
        EFG_D=round(efgd_a, 1),
        WAB=round(wab_a, 2),
        Experience=exp_a,
        EFG_O_is_avg=efgo_a_is_avg,
        EFG_D_is_avg=efgd_a_is_avg,
        Experience_is_avg=exp_a_is_avg,
    )
    coef_b = TeamCoefficients(
        AdjEM=round(adjem_b, 2),
        EFG_O=round(efgo_b, 1),
        EFG_D=round(efgd_b, 1),
        WAB=round(wab_b, 2),
        Experience=exp_b,
        EFG_O_is_avg=efgo_b_is_avg,
        EFG_D_is_avg=efgd_b_is_avg,
        Experience_is_avg=exp_b_is_avg,
    )

    def _is_penalized_with_gate(adjoe: float, adjde: float, adjem: float, season: int) -> bool:
        if _artifacts is None:
            return False
        # Hard gate: only teams below 13.0 AdjEM can be considered for the penalty.
        if adjem >= 13.0:
            return False
        return _is_penalized(adjoe, adjde, season)

    penalized_a = _is_penalized_with_gate(adjoe_a, adjde_a, adjem_a, season_a)
    penalized_b = _is_penalized_with_gate(adjoe_b, adjde_b, adjem_b, season_b)

    # ---- Matchup adjustments ----
    # AdjEM and WAB: higher is better for the team.
    # Defensive eFG% allowed: higher is worse -> NEGATIVE weight on a team's EFG_D in the matchup log-odds.
    # Tempo friction: slow teams can drag fast teams into half-court games.
    # Experience: boost effect so 20+ point gaps meaningfully move the final win %.
    # Fraudulent elite: very strong AdjEM but suspiciously low WAB teams are slightly more upset-prone.
    # Base odds from the model's normalized probabilities
    eps = 1e-9
    base_win_a = min(max(win_a, eps), 1 - eps)
    base_win_b = 1 - base_win_a
    log_odds = math.log(base_win_a / base_win_b)
    post_noise_boost = 0.0  # boosts applied after sigma shrink (tournament-grit adjustments)

    # AdjEM: higher is better; a positive (AdjEM_A - AdjEM_B) should always move odds toward A.
    # SoS-weighted tweak: fold WAB (a resume/SoS proxy) into AdjEM slightly.
    eff_adjem_a = adjem_a + SOS_ADJEM_WEIGHT * wab_a
    eff_adjem_b = adjem_b + SOS_ADJEM_WEIGHT * wab_b
    adj_gap = eff_adjem_a - eff_adjem_b

    # Experience Floor: if a favorite has lower Experience than a double-digit seed underdog,
    # reduce the favorite's effective AdjEM advantage by 20%.
    if seed_a is not None and seed_b is not None and exp_a is not None and exp_b is not None:
        try:
            sa, sb = int(seed_a), int(seed_b)
        except Exception:
            sa = sb = None
        if sa is not None and sb is not None and sa != sb:
            # A is seed-favorite
            if sa < sb and sb >= 10 and float(exp_a) < float(exp_b) and adj_gap > 0:
                adj_gap *= 0.8
            # B is seed-favorite
            if sb < sa and sa >= 10 and float(exp_b) < float(exp_a) and adj_gap < 0:
                adj_gap *= 0.8
    log_odds += ADJEM_LOGODDS_WEIGHT * adj_gap

    # WAB: higher is better; positive gap favors A.
    log_odds += WAB_LOGODDS_WEIGHT * (wab_a - wab_b)

    # Offensive/Defensive eFG%:
    # - eFG_O: higher is better (shot quality)
    # - eFG_D: higher is worse (opponent shoots better); lower is superior
    off_gap = efgo_a - efgo_b
    def_gap = efgd_b - efgd_a  # positive when A allows lower opponent eFG%
    def_w = DEF_EFG_LOGODDS_WEIGHT
    off_w = OFF_EFG_LOGODDS_WEIGHT
    # Elite Defense (Houston/Purdue rule): Sweet 16+ weighs defense 20% more than offense.
    if round_num is not None and round_num >= LATE_ROUND_MIN:
        def_w = def_w * LATE_ROUND_DEF_WEIGHT_MULT
    log_odds += off_w * off_gap
    log_odds += def_w * def_gap
    # Consistency: favor teams with lower standard deviation of scoring margin when provided.
    if margin_sd_a is not None and margin_sd_b is not None:
        try:
            # Positive when Team A is more consistent (lower SD) than Team B.
            cons_gap = float(margin_sd_b) - float(margin_sd_a)
            log_odds += CONSISTENCY_LOGODDS_WEIGHT * cons_gap
        except Exception:
            pass
    if exp_a is not None and exp_b is not None:
        exp_gap = float(exp_a) - float(exp_b)
        exp_weight = EXPERIENCE_LOGODDS_WEIGHT
        # Round-specific: Elite Eight and beyond doubles Experience weight.
        if round_num is not None and round_num >= 4:
            exp_weight *= 2.0
        log_odds += exp_weight * exp_gap
        # Experience Tiering: Composure bonus for large gaps.
        if abs(exp_gap) > COMPOSURE_GAP_MIN:
            log_odds += COMPOSURE_LOGODDS_BONUS if exp_gap > 0 else -COMPOSURE_LOGODDS_BONUS

    # Tempo Friction: when a bottom-quartile tempo team faces a top-quartile tempo team,
    # give the slow team a modest log-odds boost.
    tempo_effect = 0.0
    if by_name:
        _ensure_tempo_2026()
        bucket_a = _tempo_bucket(name_a)
        bucket_b = _tempo_bucket(name_b)
    else:
        bucket_a = tempo_bucket_a
        bucket_b = tempo_bucket_b
    if bucket_a == "slow" and bucket_b == "fast":
        tempo_effect = TEMPO_LOGODDS_WEIGHT
    elif bucket_b == "slow" and bucket_a == "fast":
        tempo_effect = -TEMPO_LOGODDS_WEIGHT
    log_odds += tempo_effect

    # Turnover Pressure: elite turnover margin vs weak ball security.
    # If Team A is elite (high TOVM) and Team B is sloppy (high TOR), boost A.
    if tovm_a is not None and tor_b is not None and float(tovm_a) >= ELITE_TOVM_MIN and float(tor_b) >= WEAK_TOR_MIN:
        log_odds += TO_PRESSURE_LOGODDS_WEIGHT
    if tovm_b is not None and tor_a is not None and float(tovm_b) >= ELITE_TOVM_MIN and float(tor_a) >= WEAK_TOR_MIN:
        log_odds -= TO_PRESSURE_LOGODDS_WEIGHT

    # Fraudulent elite check: very strong AdjEM but weak WAB get a small penalty to upset probability.
    fraud_a = adjem_a >= FRAUD_ADJEM_MIN and wab_a <= FRAUD_WAB_MAX
    fraud_b = adjem_b >= FRAUD_ADJEM_MIN and wab_b <= FRAUD_WAB_MAX
    fraud_effect = 0.0
    if fraud_a and not fraud_b:
        fraud_effect = -FRAUD_LOGODDS_PENALTY
    elif fraud_b and not fraud_a:
        fraud_effect = FRAUD_LOGODDS_PENALTY
    log_odds += fraud_effect

    # Defensive Identity boost: top field-relative defenses get a small edge.
    if field_def_rank_a is not None or field_def_rank_b is not None:
        a_top = field_def_rank_a is not None and int(field_def_rank_a) <= DEF_IDENTITY_FIELD_RANK_MAX
        b_top = field_def_rank_b is not None and int(field_def_rank_b) <= DEF_IDENTITY_FIELD_RANK_MAX
        if a_top and not b_top:
            post_noise_boost += DEF_IDENTITY_LOGODDS_BOOST
        if b_top and not a_top:
            post_noise_boost -= DEF_IDENTITY_LOGODDS_BOOST

    # Paper Tiger penalty: WAB in bottom half of seed-line peers (field-provided median).
    if seed_a is not None and seedline_wab_med_a is not None and float(wab_a) < float(seedline_wab_med_a):
        post_noise_boost -= PAPER_TIGER_LOGODDS_PENALTY
    if seed_b is not None and seedline_wab_med_b is not None and float(wab_b) < float(seedline_wab_med_b):
        post_noise_boost += PAPER_TIGER_LOGODDS_PENALTY

    # Fraudulent Elite eFG% ceiling:
    # If a Top-4 seed has offensive eFG% below the tournament median, reduce its win probability (later, multiplicative)
    # when facing a top-50 defense (proxy via AdjDE threshold).
    top4_efg_penalty_a = False
    top4_efg_penalty_b = False
    if seed_a is not None and seed_b is not None:
        _ensure_league_averages()
        if LEAGUE_MED_EFG_O is not None and LEAGUE_AVG_ADJDE is not None:
            # Approximate "Top-50 defense" by taking a cutoff from the available distribution.
            # If we don't have a distribution for a specific season, use a conservative proxy: AdjDE better than avg - 1.0
            top50_def_cut = float(LEAGUE_AVG_ADJDE) - 1.0
            try:
                sa, sb = int(seed_a), int(seed_b)
            except Exception:
                sa, sb = None, None
            if sa is not None and sa <= TOP_SEED_MAX:
                if float(efgo_a) < float(LEAGUE_MED_EFG_O) and float(adjde_b) <= top50_def_cut:
                    top4_efg_penalty_a = True
            if sb is not None and sb <= TOP_SEED_MAX:
                if float(efgo_b) < float(LEAGUE_MED_EFG_O) and float(adjde_a) <= top50_def_cut:
                    top4_efg_penalty_b = True

    # Aggressive 'fraudulent elite' aggravator:
    # If a team has bottom-25% defense (high opponent eFG% allowed) AND faces an opponent with >= +5% Experience edge,
    # make them slightly more upset-prone.
    bad_def_threshold = LEAGUE_P75_EFG_D
    if bad_def_threshold is not None and exp_a is not None and exp_b is not None:
        exp_b_over_a = float(exp_b) - float(exp_a)
        exp_a_over_b = -exp_b_over_a
        if efgd_a >= bad_def_threshold and exp_b_over_a >= FRAUD_BAD_DEF_EXP_ADV_MIN:
            log_odds -= FRAUD_BAD_DEF_LOGODDS_PENALTY
        if efgd_b >= bad_def_threshold and exp_a_over_b >= FRAUD_BAD_DEF_EXP_ADV_MIN:
            log_odds += FRAUD_BAD_DEF_LOGODDS_PENALTY

    # Momentum coefficient: underseeded double-digit team with comparable WAB gets a small boost.
    if seed_a is not None and seed_b is not None and abs(float(wab_a) - float(wab_b)) <= MOMENTUM_WAB_WITHIN:
        if int(seed_a) >= MOMENTUM_UNDERDOG_SEED_MIN and int(seed_a) > int(seed_b):
            log_odds += MOMENTUM_LOGODDS_BOOST
        if int(seed_b) >= MOMENTUM_UNDERDOG_SEED_MIN and int(seed_b) > int(seed_a):
            log_odds -= MOMENTUM_LOGODDS_BOOST

    # Standard Deviation Update: soften probabilities by shrinking log-odds.
    # Approximation for logistic-normal uncertainty: scale by sqrt(1 + (pi^2/3)*sigma^2).
    if SIM_NOISE_SIGMA > 0:
        scale = math.sqrt(1.0 + (math.pi * math.pi / 3.0) * (SIM_NOISE_SIGMA**2))
        log_odds = log_odds / scale

    # Apply any remaining post-noise boosts (momentum, paper tiger, etc.)
    log_odds += post_noise_boost
    # Logistic calibration shrink to pull extremes toward the mean.
    log_odds *= CALIBRATION_ALPHA

    win_a = 1.0 / (1.0 + math.exp(-log_odds))
    win_b = 1.0 - win_a

    # Apply top-4 low-eFG ceiling as a probability haircut (requested: reduce by 7%).
    if top4_efg_penalty_a and win_a > 0:
        win_a = max(0.0, win_a * (1.0 - OFF_EFG_BELOW_MEDIAN_PENALTY_PCT))
    if top4_efg_penalty_b and win_b > 0:
        win_b = max(0.0, win_b * (1.0 - OFF_EFG_BELOW_MEDIAN_PENALTY_PCT))
    total2 = win_a + win_b
    if total2 > 0:
        win_a = win_a / total2
        win_b = win_b / total2

    # Humble cap: never allow a favorite to exceed 0.88 win probability.
    if win_a > 0.92:
        win_a = 0.88
        win_b = 0.12

    # Seed-line cap: in Round 1, no team is allowed > 90% win probability.
    if round_num == 1:
        win_a = min(max(win_a, 0.10), 0.90)
        win_b = 1.0 - win_a

    # Model summary: explain favoritism using the same matchup weights used for log-odds.
    favored = name_a if win_a >= win_b else name_b
    is_a_favored = favored == name_a

    if is_a_favored:
        adj_gap = adjem_a - adjem_b
        wab_gap = wab_a - wab_b
        def_gap_fav = efgd_b - efgd_a  # positive when A allows lower opponent eFG%
        if exp_a is not None and exp_b is not None:
            exp_gap_fav = float(exp_a) - float(exp_b)
        else:
            exp_gap_fav = None
    else:
        adj_gap = adjem_b - adjem_a
        wab_gap = wab_b - wab_a
        def_gap_fav = efgd_a - efgd_b  # positive when B allows lower opponent eFG%
        if exp_a is not None and exp_b is not None:
            exp_gap_fav = float(exp_b) - float(exp_a)
        else:
            exp_gap_fav = None

    contribs: dict[str, float] = {
        "AdjEM": ADJEM_LOGODDS_WEIGHT * adj_gap,
        "WAB": WAB_LOGODDS_WEIGHT * wab_gap,
        "DefEFG": DEF_EFG_LOGODDS_WEIGHT * def_gap_fav,
    }
    if exp_gap_fav is not None:
        contribs["Experience"] = EXPERIENCE_LOGODDS_WEIGHT * exp_gap_fav

    # Tempo contribution for favored team viewpoint
    tempo_contrib = 0.0
    if by_name and _TEMPO_BY_TEAM is not None:
        # Favor whichever side is slow when the other is fast
        _ensure_tempo_2026()
        fav_name = favored
        other_name = name_b if is_a_favored else name_a
        fav_bucket = _tempo_bucket(fav_name)
        other_bucket = _tempo_bucket(other_name)
        if fav_bucket == "slow" and other_bucket == "fast":
            tempo_contrib = TEMPO_LOGODDS_WEIGHT
    if tempo_contrib != 0.0:
        contribs["Tempo"] = tempo_contrib

    # Turnover Pressure contribution (favored-team perspective)
    to_contrib = 0.0
    if is_a_favored:
        if tovm_a is not None and tor_b is not None and float(tovm_a) >= ELITE_TOVM_MIN and float(tor_b) >= WEAK_TOR_MIN:
            to_contrib = TO_PRESSURE_LOGODDS_WEIGHT
    else:
        if tovm_b is not None and tor_a is not None and float(tovm_b) >= ELITE_TOVM_MIN and float(tor_a) >= WEAK_TOR_MIN:
            to_contrib = TO_PRESSURE_LOGODDS_WEIGHT
    if to_contrib != 0.0:
        contribs["Turnovers"] = to_contrib

    # Only consider stats that actually help the favored team (positive contribution);
    # fall back to the largest contribution if all are <= 0.
    positive = {k: v for k, v in contribs.items() if v > 0}
    target = positive if positive else contribs
    best_stat = max(target, key=lambda k: target[k])

    stat_labels = {
        "AdjEM": "Adjusted Efficiency Margin",
        "WAB": "Wins Above Bubble (WAB)",
        "DefEFG": "Defensive eFG% (opponent shooting allowed)",
        "Experience": "Experience (Elite %)",
        "Tempo": "Tempo profile (slow vs fast clash)",
        "Turnovers": "Turnover Pressure (elite margin vs weak security)",
    }
    stat_label = stat_labels.get(best_stat, best_stat)
    model_summary = f"{favored} is favored primarily due to their superior {stat_label}."

    # Veteran Advantage: call out large Experience gaps explicitly.
    if exp_gap_fav is not None and exp_gap_fav >= 10.0:
        model_summary += f" They also enjoy a Veteran Advantage with about {exp_gap_fav:.1f}% more Experience."

    return PredictResponse(
        team_a=TeamProbability(name=name_a, win_probability=round(win_a, 4), champion_probability=round(prob_a_adj, 4)),
        team_b=TeamProbability(name=name_b, win_probability=round(win_b, 4), champion_probability=round(prob_b_adj, 4)),
        coefficients_a=coef_a,
        coefficients_b=coef_b,
        penalized_a=penalized_a,
        penalized_b=penalized_b,
        model_summary=model_summary,
    )
