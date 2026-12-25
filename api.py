import json
import secrets
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
LEAGUES_PATH = BASE_DIR / "leagues.json"
KEYS_PATH = BASE_DIR / "api_keys.json"

app = FastAPI(title="ANALİZ360 Futbol API", version="1.0.0")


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


@app.get("/")
def root() -> Dict[str, Any]:
    return {"status": "ok", "service": "ANALİZ360 Futbol API"}


@app.get("/v1/leagues")
def get_leagues() -> Dict[str, Any]:
    leagues = load_leagues()
    return {"count": len(leagues), "leagues": leagues}


@app.post("/v1/keys")
def manage_keys(payload: KeyRequest) -> Dict[str, Any]:
    keys = load_keys()
    if payload.api_key:
        valid = any(
            (k.get("key") == payload.api_key or k == payload.api_key)
            for k in keys
        )
        return {"valid": valid}

    new_key = f"a360_{secrets.token_hex(12)}"
    keys.append({"label": payload.label, "key": new_key})
    save_keys(keys)
    return {"created": True, "label": payload.label, "api_key": new_key}


@app.post("/v1/predict")
def predict(
    payload: PredictRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    keys = load_keys()
    if keys and x_api_key:
        valid = any(
            (k.get("key") == x_api_key or k == x_api_key)
            for k in keys
        )
        if not valid:
            raise HTTPException(status_code=401, detail="Geçersiz API anahtarı")

    leagues = {l.get("id"): l for l in load_leagues() if isinstance(l, dict)}
    league_info = leagues.get(payload.league_id)

    return {
        "league_id": payload.league_id,
        "league_found": league_info is not None,
        "match": f"{payload.home_team} vs {payload.away_team}",
        "market": payload.market,
        "confidence": 0.65,
        "source": "cache_or_model",
    }
