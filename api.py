import json
import math
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Futbol API", version="1.3.0")

BASE_DIR = Path(__file__).resolve().parent
KEYS_FILE = BASE_DIR / "api_keys.json"
LEAGUES_FILE = BASE_DIR / "leagues.json"

FOOTBALL_API_KEY = os.getenv("FOOTBALL_API_KEY", "").strip()
FOOTBALL_API_BASE = os.getenv(
    "FOOTBALL_API_BASE",
    "https://api.sportmonks.com/v3/football",
).rstrip("/")

LEAGUE_PROVIDER_MAP = {
    "EN1": 8,      # Premier League
    "TR1": 600,    # Süper Lig
    "ES1": 564,    # La Liga
    "IT1": 384,    # Serie A
    "DE1": 82,     # Bundesliga
    "FR1": 301,    # Ligue 1
    "UCL": 2,      # UEFA Champions League
}

CACHE_TTL_SECONDS = 600
_FIXTURES_CACHE: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def load_keys() -> List[Dict[str, Any]]:
    if not KEYS_FILE.exists():
        return []
    try:
        data = json.loads(KEYS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_keys(keys: List[Dict[str, Any]]) -> None:
    KEYS_FILE.write_text(json.dumps(keys, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_api_key(x_api_key: Optional[str]) -> None:
    keys = load_keys()
    active_keys = {
        k.get("api_key")
        for k in keys
        if isinstance(k, dict) and k.get("active", True) and k.get("api_key")
    }
    if not active_keys:
        return
    if not x_api_key or x_api_key not in active_keys:
        raise HTTPException(status_code=401, detail="Geçersiz veya eksik X-API-Key")


def load_leagues() -> List[Dict[str, Any]]:
    default_leagues = [
        {"id": "EN1", "name": "Premier League"},
        {"id": "TR1", "name": "Süper Lig"},
        {"id": "ES1", "name": "La Liga"},
        {"id": "IT1", "name": "Serie A"},
        {"id": "DE1", "name": "Bundesliga"},
        {"id": "FR1", "name": "Ligue 1"},
        {"id": "UCL", "name": "UEFA Champions League"},
    ]
    if not LEAGUES_FILE.exists():
        return default_leagues
    try:
        data = json.loads(LEAGUES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
        return default_leagues
    except Exception:
        return default_leagues


class KeyCreateRequest(BaseModel):
    label: str = "client"


class MatchStats(BaseModel):
    home_gf: float = 1.4
    home_ga: float = 1.1
    away_gf: float = 1.2
    away_ga: float = 1.3
    home_corners: float = 5.2
    away_corners: float = 4.6
    home_form_pts: float = 9.0       # Son 5 maç puanı (0-15)
    away_form_pts: float = 8.0       # Son 5 maç puanı (0-15)
    congestion_diff: float = 0.0     # Pozitifse ev sahibi daha dinç


class PredictRequest(BaseModel):
    league_id: str
    home_team: str
    away_team: str
    market: str = "1X2"
    stats: Optional[MatchStats] = None
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    corners_over_8_5_odds: Optional[float] = None
    corners_over_9_5_odds: Optional[float] = None


def poisson_pmf(k: int, lam: float) -> float:
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)


def _extract_fixture_teams(item: Dict[str, Any]) -> Tuple[str, str]:
    participants = item.get("participants") or []
    home_name = "Home"
    away_name = "Away"
    for p in participants:
        if not isinstance(p, dict):
            continue
        loc = (p.get("meta") or {}).get("location")
        if loc == "home":
            home_name = p.get("name") or home_name
        elif loc == "away":
            away_name = p.get("name") or away_name
    return home_name, away_name


def _value_edge(prob: float, odds: Optional[float]) -> Optional[float]:
    if not odds or odds <= 1.0:
        return None
    implied = 1.0 / odds
    return round((prob - implied) * 100, 1)


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "1.3.0",
        "provider_configured": bool(FOOTBALL_API_KEY),
        "provider_base": FOOTBALL_API_BASE,
    }


@app.get("/v1/leagues")
def get_leagues(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    leagues = load_leagues()
    return {"count": len(leagues), "leagues": leagues}


@app.post("/v1/keys")
def create_key(payload: KeyCreateRequest) -> Dict[str, Any]:
    keys = load_keys()
    api_key = f"a360_{secrets.token_hex(12)}"
    record = {
        "label": payload.label,
        "api_key": api_key,
        "active": True,
        "created_at": int(time.time()),
    }
    keys.append(record)
    save_keys(keys)
    return {"created": True, "label": payload.label, "api_key": api_key}


@app.get("/v1/fixtures/today")
def get_fixtures_today(
    date: str,
    league_id: Optional[str] = None,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_api_key(x_api_key)

    if not FOOTBALL_API_KEY:
        raise HTTPException(status_code=503, detail="FOOTBALL_API_KEY tanımlı değil")

    cache_key = f"{date}:{league_id or 'ALL'}"
    now = time.time()
    cached = _FIXTURES_CACHE.get(cache_key)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    url = f"{FOOTBALL_API_BASE}/fixtures/date/{date}"
    params = {
        "api_token": FOOTBALL_API_KEY,
        "include": "participants;league;state",
    }

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.get(url, params=params)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Sağlayıcı bağlantı hatası: {exc}")

    if resp.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Sportmonks hata döndürdü: {resp.status_code}",
        )

    raw_data = resp.json().get("data") or []
    target_provider_league_id = LEAGUE_PROVIDER_MAP.get(league_id.upper()) if league_id else None

    fixtures: List[Dict[str, Any]] = []
    for item in raw_data:
        if not isinstance(item, dict):
            continue
        provider_league_id = item.get("league_id")
        if target_provider_league_id and provider_league_id != target_provider_league_id:
            continue

        league_obj = item.get("league") or {}
        state_obj = item.get("state") or {}
        home_team, away_team = _extract_fixture_teams(item)

        fixtures.append(
            {
                "fixture_id": item.get("id"),
                "date": item.get("starting_at"),
                "status": state_obj.get("short_name") or state_obj.get("state") or "NS",
                "league_name": league_obj.get("name") or "",
                "home_team": home_team,
                "away_team": away_team,
            }
        )

    result = {
        "date": date,
        "league_id": league_id,
        "count": len(fixtures),
        "fixtures": fixtures,
    }
    _FIXTURES_CACHE[cache_key] = (now, result)
    return result


@app.post("/v1/predict")
def predict(
    payload: PredictRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    league_code = payload.league_id.upper()
    leagues = {str(l.get("id", "")).upper(): l for l in load_leagues() if isinstance(l, dict)}
    league_info = leagues.get(league_code)

    has_stats = payload.stats is not None
    stats = payload.stats or MatchStats()

    # Form ve dinlenme etkisi (sınırlı ve dengeli)
    form_diff = max(min(stats.home_form_pts - stats.away_form_pts, 12.0), -12.0)
    rest_diff = max(min(stats.congestion_diff, 3.0), -3.0)

    form_factor = 1.0 + (form_diff * 0.015)
    rest_factor = 1.0 + (rest_diff * 0.02)

    # Beklenen gol (xG yaklaşımı)
    lam_home = max(0.35, ((stats.home_gf + stats.away_ga) / 2.0) * form_factor * rest_factor)
    lam_away = max(0.30, ((stats.away_gf + stats.home_ga) / 2.0) / max(rest_factor, 0.85))

    # 0-6 gol matrisiyle Poisson dağılımı
    home_win = draw = away_win = over_25 = btts_yes = 0.0
    max_g = 6
    for h in range(max_g + 1):
        ph = poisson_pmf(h, lam_home)
        for a in range(max_g + 1):
            pa = poisson_pmf(a, lam_away)
            p = ph * pa
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if (h + a) >= 3:
                over_25 += p
            if h >= 1 and a >= 1:
                btts_yes += p

    total_1x2 = max(home_win + draw + away_win, 1e-9)
    probs_1x2 = {
        "home": round(home_win / total_1x2, 4),
        "draw": round(draw / total_1x2, 4),
        "away": round(away_win / total_1x2, 4),
    }

    dc_1x = min(probs_1x2["home"] + probs_1x2["draw"], 0.99)
    dc_x2 = min(probs_1x2["draw"] + probs_1x2["away"], 0.99)
    under_25 = max(1.0 - over_25, 0.01)

    # Korner beklentisi
    exp_corners = (stats.home_corners + stats.away_corners) * (0.96 + 0.01 * rest_diff)
    over_85_corners = 1.0 / (1.0 + math.exp(-(exp_corners - 8.5) * 0.65))
    over_95_corners = 1.0 / (1.0 + math.exp(-(exp_corners - 9.5) * 0.65))

    candidates: List[Dict[str, Any]] = [
        {
            "pick": "2.5 Üst",
            "confidence_pct": round(over_25 * 100, 1),
            "fair_odds": round(1.0 / max(over_25, 0.01), 2),
            "value_edge_pct": _value_edge(over_25, payload.over_2_5_odds),
            "risk": "Orta",
        },
        {
            "pick": "2.5 Alt",
            "confidence_pct": round(under_25 * 100, 1),
            "fair_odds": round(1.0 / under_25, 2),
            "value_edge_pct": None,
            "risk": "Orta",
        },
        {
            "pick": f"1X Çifte Şans ({payload.home_team})",
            "confidence_pct": round(dc_1x * 100, 1),
            "fair_odds": round(1.0 / dc_1x, 2),
            "value_edge_pct": None,
            "risk": "Düşük",
        },
        {
            "pick": f"X2 Çifte Şans ({payload.away_team})",
            "confidence_pct": round(dc_x2 * 100, 1),
            "fair_odds": round(1.0 / dc_x2, 2),
            "value_edge_pct": None,
            "risk": "Düşük",
        },
        {
            "pick": "KG Var",
            "confidence_pct": round(btts_yes * 100, 1),
            "fair_odds": round(1.0 / max(btts_yes, 0.01), 2),
            "value_edge_pct": None,
            "risk": "Orta",
        },
        {
            "pick": "8.5 Korner Üst",
            "confidence_pct": round(over_85_corners * 100, 1),
            "fair_odds": round(1.0 / max(over_85_corners, 0.01), 2),
            "value_edge_pct": _value_edge(over_85_corners, payload.corners_over_8_5_odds),
            "risk": "Orta",
        },
        {
            "pick": "9.5 Korner Üst",
            "confidence_pct": round(over_95_corners * 100, 1),
            "fair_odds": round(1.0 / max(over_95_corners, 0.01), 2),
            "value_edge_pct": _value_edge(over_95_corners, payload.corners_over_9_5_odds),
            "risk": "Orta-Yüksek",
        },
    ]

    candidates.sort(key=lambda c: c["confidence_pct"], reverse=True)

    return {
        "league_id": league_code,
        "league_found": league_info is not None,
        "match": f"{payload.home_team} vs {payload.away_team}",
        "model": "poisson_stats_v1",
        "stats_provided": has_stats,
        "expected_goals": {
            "home": round(lam_home, 2),
            "away": round(lam_away, 2),
        },
        "expected_corners": round(exp_corners, 1),
        "probabilities_1x2": probs_1x2,
        "fair_odds_1x2": {k: round(1.0 / max(v, 0.01), 2) for k, v in probs_1x2.items()},
        "best_play": candidates[0],
        "all_options": candidates,
        "note": (
            "Takım istatistikleri kullanıldı."
            if has_stats
            else "İstatistik gönderilmediği için varsayılan temel değerlerle hesaplandı."
        ),
    }
