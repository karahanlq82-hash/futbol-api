import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Futbol API", version="1.2.0")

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
    if not LEAGUES_FILE.exists():
        return [
            {"id": "EN1", "name": "Premier League"},
            {"id": "TR1", "name": "Süper Lig"},
            {"id": "ES1", "name": "La Liga"},
            {"id": "IT1", "name": "Serie A"},
            {"id": "DE1", "name": "Bundesliga"},
            {"id": "FR1", "name": "Ligue 1"},
            {"id": "UCL", "name": "UEFA Champions League"},
        ]
    try:
        data = json.loads(LEAGUES_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


class KeyCreateRequest(BaseModel):
    label: str = "client"


class PredictRequest(BaseModel):
    league_id: str
    home_team: str
    away_team: str
    market: str = "1X2"
    home_odds: Optional[float] = None
    draw_odds: Optional[float] = None
    away_odds: Optional[float] = None
    over_2_5_odds: Optional[float] = None
    under_2_5_odds: Optional[float] = None
    btts_yes_odds: Optional[float] = None


def _clean_two_way_probs(
    odds_a: Optional[float],
    odds_b: Optional[float],
    fallback_a: float,
) -> Tuple[float, float, str]:
    if odds_a and odds_b and odds_a > 1.0 and odds_b > 1.0:
        inv_a = 1.0 / odds_a
        inv_b = 1.0 / odds_b
        total = inv_a + inv_b
        pa = round(inv_a / total, 4)
        pb = round(1.0 - pa, 4)
        return pa, pb, "market_odds"
    if odds_a and odds_a > 1.0:
        pa = round(min(max((1.0 / odds_a) * 0.94, 0.15), 0.90), 4)
        return pa, round(1.0 - pa, 4), "single_odds_est"
    return fallback_a, round(1.0 - fallback_a, 4), "baseline"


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


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "status": "ok",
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
    leagues = {l.get("id"): l for l in load_leagues() if isinstance(l, dict)}
    league_info = leagues.get(payload.league_id.upper()) or leagues.get(payload.league_id)

    if (
        payload.home_odds
        and payload.draw_odds
        and payload.away_odds
        and min(payload.home_odds, payload.draw_odds, payload.away_odds) > 1.0
    ):
        inv_h = 1.0 / payload.home_odds
        inv_d = 1.0 / payload.draw_odds
        inv_a = 1.0 / payload.away_odds
        total = inv_h + inv_d + inv_a
        probs_1x2 = {
            "home": round(inv_h / total, 4),
            "draw": round(inv_d / total, 4),
            "away": round(inv_a / total, 4),
        }
        odds_source = "provided_market_odds"
    else:
        base_home = 0.44 if payload.league_id.upper() in {"EN1", "DE1", "ES1", "TR1"} else 0.42
        probs_1x2 = {
            "home": base_home,
            "draw": 0.28,
            "away": round(1.0 - base_home - 0.28, 4),
        }
        odds_source = "baseline_model"

    fair_odds_1x2 = {k: round(1.0 / v, 2) for k, v in probs_1x2.items()}

    over_prob, under_prob, ou_source = _clean_two_way_probs(
        payload.over_2_5_odds,
        payload.under_2_5_odds,
        fallback_a=0.56 if payload.league_id.upper() in {"EN1", "DE1"} else 0.52,
    )

    if payload.btts_yes_odds and payload.btts_yes_odds > 1.0:
        btts_prob = round(min(max((1.0 / payload.btts_yes_odds) * 0.94, 0.20), 0.85), 4)
    else:
        btts_prob = round(min(max(0.45 + probs_1x2["draw"] * 0.45, 0.40), 0.72), 4)

    dc_1x = max(probs_1x2["home"] + probs_1x2["draw"], 0.01)
    dc_x2 = max(probs_1x2["draw"] + probs_1x2["away"], 0.01)

    candidates = [
        {
            "pick": "2.5 Üst",
            "confidence_pct": round(over_prob * 100, 1),
            "fair_odds": round(1.0 / max(over_prob, 0.01), 2),
            "risk": "Orta",
        },
        {
            "pick": "2.5 Alt",
            "confidence_pct": round(under_prob * 100, 1),
            "fair_odds": round(1.0 / max(under_prob, 0.01), 2),
            "risk": "Orta",
        },
        {
            "pick": f"1X Çifte Şans ({payload.home_team})",
            "confidence_pct": round(dc_1x * 100, 1),
            "fair_odds": round(1.0 / dc_1x, 2),
            "risk": "Düşük",
        },
        {
            "pick": f"X2 Çifte Şans ({payload.away_team})",
            "confidence_pct": round(dc_x2 * 100, 1),
            "fair_odds": round(1.0 / dc_x2, 2),
            "risk": "Düşük",
        },
        {
            "pick": "KG Var",
            "confidence_pct": round(btts_prob * 100, 1),
            "fair_odds": round(1.0 / max(btts_prob, 0.01), 2),
            "risk": "Orta",
        },
    ]

    best_play = max(candidates, key=lambda c: c["confidence_pct"])

    return {
        "league_id": payload.league_id.upper(),
        "league_found": league_info is not None,
        "match": f"{payload.home_team} vs {payload.away_team}",
        "odds_source": odds_source,
        "ou_source": ou_source,
        "fair_odds_1x2": fair_odds_1x2,
        "best_play": best_play,
        "all_options": sorted(candidates, key=lambda c: c["confidence_pct"], reverse=True),
    }
