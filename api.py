import hashlib
import json
import os
import secrets
from datetime import datetime, timezone
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="77 Lig Futbol Analiz ve Tahmin API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

KEYS_FILE = "api_keys.json"
LEAGUES_FILE = "leagues.json"


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def load_json(path: str, default: dict) -> dict:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else default
    except Exception:
        return default


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_leagues() -> list[str]:
    data = load_json(LEAGUES_FILE, {"leagues": []})
    leagues = data.get("leagues", [])
    return leagues if isinstance(leagues, list) else []


class CreateKeyIn(BaseModel):
    name: str = "site-backend"
    daily_limit: int = Field(default=500, ge=1, le=100000)
    allowed_leagues: list[str] = Field(default_factory=lambda: ["ALL"])


class PredictIn(BaseModel):
    league: str
    home_team: str
    away_team: str
    home_goals_avg: float = Field(ge=0, le=10)
    away_goals_avg: float = Field(ge=0, le=10)
    home_corners_avg: float = Field(ge=0, le=20)
    away_corners_avg: float = Field(ge=0, le=20)
    home_form_pts: float = Field(default=7.5, ge=0, le=15)
    away_form_pts: float = Field(default=6.0, ge=0, le=15)


@app.get("/")
def root():
    return {"status": "ok", "service": "77 Lig Futbol Analiz ve Tahmin API"}


@app.get("/v1/leagues")
def list_leagues():
    leagues = get_leagues()
    return {"count": len(leagues), "leagues": leagues}


@app.post("/v1/keys")
def create_key(body: CreateKeyIn):
    raw_key = f"fa_live_{secrets.token_hex(16)}"
    key_hash = hash_key(raw_key)

    db = load_json(KEYS_FILE, {})
    db[key_hash] = {
        "name": body.name,
        "prefix": raw_key[:14],
        "daily_limit": body.daily_limit,
        "used_today": 0,
        "last_reset": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "allowed_leagues": body.allowed_leagues,
        "active": True,
    }
    save_json(KEYS_FILE, db)

    return {
        "api_key": raw_key,
        "name": body.name,
        "daily_limit": body.daily_limit,
        "allowed_leagues": body.allowed_leagues,
    }


@app.post("/v1/predict")
def predict(body: PredictIn, authorization: str = Header(default="")):
    leagues = get_leagues()
    if leagues and body.league not in leagues:
        raise HTTPException(status_code=400, detail="Lig 77 liglik listede bulunamadi")

    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Bearer API anahtari gerekli")

    raw_key = authorization.replace("Bearer ", "", 1).strip()
    key_hash = hash_key(raw_key)

    db = load_json(KEYS_FILE, {})
    record = db.get(key_hash)
    if record is None:
        record = db.get(raw_key)

    if not isinstance(record, dict) or not record.get("active", False):
        raise HTTPException(status_code=401, detail="Gecersiz veya pasif anahtar")

    allowed = record.get("allowed_leagues", ["ALL"])
    if "ALL" not in allowed and body.league not in allowed:
        raise HTTPException(status_code=403, detail="Bu anahtar secilen lige yetkili degil")

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    last_reset = record.get("last_reset")
    if last_reset != today:
        record["used_today"] = 0
        record["last_reset"] = today

    used_today = int(record.get("used_today", 0))
    daily_limit = int(record.get("daily_limit", 500))

    if used_today >= daily_limit:
        raise HTTPException(status_code=429, detail="Gunluk istek limiti doldu")

    record["used_today"] = used_today + 1
    save_json(KEYS_FILE, db)

    exp_goals = round((body.home_goals_avg + body.away_goals_avg) * 0.95, 2)
    exp_corners = round(body.home_corners_avg + body.away_corners_avg, 2)
    form_diff = round(body.home_form_pts - body.away_form_pts, 2)

    if form_diff >= 3.0:
        lean = f"{body.home_team} (Ev Sahibi Avantajli)"
    elif form_diff <= -3.0:
        lean = f"{body.away_team} (Deplasman Avantajli)"
    else:
        lean = "Dengeli Mac"

    btts_score = min(100, int((min(body.home_goals_avg, body.away_goals_avg) / 1.5) * 100))

    return {
        "client": record.get("name", "client"),
        "remaining_today": max(0, daily_limit - record["used_today"]),
        "league": body.league,
        "match": f"{body.home_team} vs {body.away_team}",
        "lean": lean,
        "expected_goals": exp_goals,
        "expected_corners": exp_corners,
        "btts_probability_hint": f"%{btts_score}",
        "picks": {
            "over_2_5_goals": exp_goals >= 2.65,
            "over_9_5_corners": exp_corners >= 10.0,
            "btts_yes": btts_score >= 60,
        },
    }
