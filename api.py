import json
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
LEAGUES_PATH = BASE_DIR / "leagues.json"
KEYS_PATH = BASE_DIR / "api_keys.json"

FOOTBALL_API_KEY = os.getenv("FOOTBALL_API_KEY", "").strip()
FOOTBALL_API_BASE = os.getenv(
    "FOOTBALL_API_BASE",
    "https://api.sportmonks.com/v3/football",
).rstrip("/")
CACHE_TTL_SECONDS = 600  # 10 dakika

# İç lig kodu -> Sportmonks league_id eşleşmesi (kendi planındaki ID'lere göre güncelle)
LEAGUE_PROVIDER_MAP: Dict[str, int] = {
    "TR1": 600,
    "EN1": 8,
    "ES1": 564,
    "IT1": 384,
    "DE1": 82,
    "FR1": 301,
    "UCL": 2,
}

_FIXTURE_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}

app = FastAPI(title="ANALİZ360 Futbol API", version="1.1.0")


class KeyRequest(BaseModel):
    label: str = "client"
    api_key: Optional[str] = None


class PredictRequest(BaseModel):
    league_id: str
    home_team: str
    away_team: str
    market: str = "1X2"


def load_leagues() -> List[Dict[str, Any]]:
    if not LEAGUES_PATH.exists():
        return []
    with LEAGUES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)

    raw_items: List[Any] = []
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        if isinstance(data.get("leagues"), list):
            raw_items = data["leagues"]
        else:
            for key in ("tier_1_core", "tier_2_expanded", "tier_3_fallback_only"):
                items = data.get(key, [])
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            entry = dict(item)
                            entry.setdefault("tier", key)
                            raw_items.append(entry)
                        else:
                            raw_items.append(item)

    normalized: List[Dict[str, Any]] = []
    for item in raw_items:
        if isinstance(item, str):
            normalized.append({"id": item})
        elif isinstance(item, dict) and item.get("id"):
            normalized.append(item)
    return normalized


def load_keys() -> List[Dict[str, Any]]:
    if not KEYS_PATH.exists():
        return []
    with KEYS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("keys"), list):
        return data["keys"]
    return []


def save_keys(keys: List[Dict[str, Any]]) -> None:
    with KEYS_PATH.open("w", encoding="utf-8") as f:
        json.dump(keys, f, ensure_ascii=False, indent=2)


def verify_api_key(x_api_key: Optional[str]) -> None:
    keys = load_keys()
    if not keys:
        return
    if not x_api_key:
        raise HTTPException(status_code=401, detail="X-API-Key gerekli")
    valid = any((k.get("key") == x_api_key or k == x_api_key) for k in keys)
    if not valid:
        raise HTTPException(status_code=401, detail="Geçersiz API anahtarı")


def _extract_teams(item: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    participants = item.get("participants") or []
    home_team: Optional[str] = None
    away_team: Optional[str] = None

    for team in participants:
        if not isinstance(team, dict):
            continue
        meta = team.get("meta") or {}
        location = meta.get("location")
        if location == "home":
            home_team = team.get("name")
        elif location == "away":
            away_team = team.get("name")

    if home_team is None and len(participants) >= 1 and isinstance(participants[0], dict):
        home_team = participants[0].get("name")
    if away_team is None and len(participants) >= 2 and isinstance(participants[1], dict):
        away_team = participants[1].get("name")

    return home_team, away_team


async def fetch_fixtures(date_str: str, league_id: Optional[str] = None) -> List[Dict[str, Any]]:
    if not FOOTBALL_API_KEY:
        raise HTTPException(status_code=503, detail="FOOTBALL_API_KEY tanımlı değil")

    provider_league_id = LEAGUE_PROVIDER_MAP.get(league_id) if league_id else None
    cache_key = f"{date_str}:{provider_league_id or league_id or 'ALL'}"
    now = time.time()
    cached = _FIXTURE_CACHE.get(cache_key)
    if cached and (now - cached[0]) < CACHE_TTL_SECONDS:
        return cached[1]

    url = f"{FOOTBALL_API_BASE}/fixtures/date/{date_str}"
    params: Dict[str, Any] = {
        "api_token": FOOTBALL_API_KEY,
        "include": "participants;league;state",
    }

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=502,
                    detail=f"Dış API hatası: {resp.status_code}",
                )
            payload = resp.json()
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Dış API bağlantı hatası: {exc}") from exc

    raw_items = payload.get("data") or []
    fixtures: List[Dict[str, Any]] = []

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_league_id = item.get("league_id")
        if provider_league_id is not None and item_league_id != provider_league_id:
            continue

        home_team, away_team = _extract_teams(item)
        league_obj = item.get("league") or {}
        state_obj = item.get("state") or {}

        fixtures.append({
            "fixture_id": item.get("id"),
            "date": item.get("starting_at"),
            "status": state_obj.get("short_name") or state_obj.get("state"),
            "league_name": league_obj.get("name"),
            "home_team": home_team,
            "away_team": away_team,
        })

    _FIXTURE_CACHE[cache_key] = (now, fixtures)
    return fixtures


@app.get("/")
def root() -> Dict[str, Any]:
    return {"status": "ok", "service": "ANALİZ360 Futbol API"}


@app.get("/v1/leagues")
def get_leagues(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    leagues = load_leagues()
    return {"count": len(leagues), "leagues": leagues}


@app.post("/v1/keys")
def manage_keys(payload: KeyRequest) -> Dict[str, Any]:
    keys = load_keys()
    if payload.api_key:
        valid = any((k.get("key") == payload.api_key or k == payload.api_key) for k in keys)
        return {"valid": valid}
    new_key = f"a360_{secrets.token_hex(12)}"
    keys.append({"label": payload.label, "key": new_key})
    save_keys(keys)
    return {"created": True, "label": payload.label, "api_key": new_key}


@app.get("/v1/fixtures/today")
async def fixtures_today(
    date: str,
    league_id: Optional[str] = None,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    items = await fetch_fixtures(date_str=date, league_id=league_id)
    return {"date": date, "league_id": league_id, "count": len(items), "fixtures": items}


@app.post("/v1/predict")
def predict(
    payload: PredictRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    leagues = {l.get("id"): l for l in load_leagues() if isinstance(l, dict)}
    league_info = leagues.get(payload.league_id)

    return {
        "league_id": payload.league_id,
        "league_found": league_info is not None,
        "match": f"{payload.home_team} vs {payload.away_team}",
        "market": payload.market,
        "confidence": 0.65,
        "source": "live_provider_ready",
    }
