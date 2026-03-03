"""
Parse sos_data.txt: extract Team name and 'Elite %' from the Overall section (first % in each block).
Maps to canonical team key for fuzzy matching (N.C. State <-> NC State).
"""
import re
from pathlib import Path
import difflib

BASE_DIR = Path(__file__).resolve().parent
SOS_DATA_PATH = BASE_DIR / "sos_data.txt"

# Reuse same canonicalization as get_data for consistent matching
from get_data import _team_canonical

# Optional 2026 experience overrides by canonical team name (Elite % values).
# These are based on verified returning-minute data as of March 2, 2026.
EXP_OVERRIDE_2026: dict[str, float] = {
    _team_canonical("Duke"): 30.0,
    _team_canonical("Michigan"): 38.0,
    _team_canonical("Florida"): 40.0,
    _team_canonical("Arizona"): 35.0,
}


def _parse_sos_elite_pct(path: str | Path = SOS_DATA_PATH) -> dict[str, float]:
    """
    Parse sos_data.txt. Each team block has a first line: rank \\t Team \\t Conf \\t NN %
    That NN is the 'Elite %' from the Overall section. Returns dict[canonical_team_name -> elite_pct].
    Supports tab or multiple-space separation; strips BOM.
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return {}
    out: dict[str, float] = {}
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Tab or multiple spaces
            parts = line.split("\t") if "\t" in line else line.split(None, 3)
            if len(parts) < 4:
                continue
            # Fourth column: "36 %" or "36%"
            pct_str = parts[3].strip()
            m = re.match(r"^(\d+)\s*%?\s*$", pct_str)
            if not m:
                continue
            team_name = parts[1].strip()
            if not team_name or team_name.isdigit():
                continue
            pct = float(m.group(1))
            key = _team_canonical(team_name)
            out[key] = pct
            # Debug: show every successfully parsed team + Experience value
            try:
                print(f"DEBUG: Parsed Experience for {key}: {pct}")
            except Exception:
                # Printing should never break parsing
                pass
    return out


# Module-level cache
_sos_cache: dict[str, float] | None = None


def get_sos_experience(path: str | Path = SOS_DATA_PATH) -> dict[str, float]:
    """Cached dict of canonical_team -> Elite % (Experience) from sos_data.txt."""
    global _sos_cache
    if _sos_cache is None:
        _sos_cache = _parse_sos_elite_pct(path)
        try:
            print(f"DEBUG: Loaded SOS Experience cache for {len(_sos_cache)} teams from {path}")
        except Exception:
            pass
    return _sos_cache


def get_experience_for_team(team_name: str, path: str | Path = SOS_DATA_PATH) -> float | None:
    """
    Look up Experience (Elite %) for a team by name.
    1) Canonical exact match (N.C. State <-> NC State via _team_canonical)
    2) If not found, fuzzy match using difflib.get_close_matches on canonical keys.
    Returns None if still not found.
    """
    sos = get_sos_experience(path)
    key = _team_canonical(team_name)

    # Check 2026 overrides first (by canonical key).
    value = EXP_OVERRIDE_2026.get(key)
    if value is None:
        value = sos.get(key)
    if value is None and sos:
        # Fuzzy match on canonical keys for near-misses (e.g. punctuation or spacing differences).
        close = difflib.get_close_matches(key, list(sos.keys()), n=1, cutoff=0.86)
        if close:
            fuzzy_key = close[0]
            value = sos.get(fuzzy_key)
            key = fuzzy_key  # for debug/logging
    try:
        if value is not None:
            # Match requested debug string for successful lookups
            print(f"DEBUG: Found Experience for {key}: {value}")
        else:
            print(f"DEBUG: No Experience for {key} (team_name='{team_name}')")
    except Exception:
        pass
    return value
