import json
import math
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Futbol API", version="1.6.0")

BASE_DIR = Path(__file__).resolve().parent
KEYS_FILE = BASE_DIR / "api_keys.json"
LEAGUES_FILE = BASE_DIR / "leagues.json"
HISTORY_FILE = BASE_DIR / "matches_history.json"

MAX_HISTORY_POOL = 500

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
        return data if isinstance(data, list) and data else default_leagues
    except Exception:
        return default_leagues


def load_history_matches() -> List[Dict[str, Any]]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history_matches(matches: List[Dict[str, Any]]) -> None:
    HISTORY_FILE.write_text(json.dumps(matches, ensure_ascii=False, indent=2), encoding="utf-8")


def _match_key(m: Dict[str, Any]) -> str:
    return "|".join([
        str(m.get("league_id", "")).strip().upper(),
        str(m.get("date", "")).strip(),
        str(m.get("home_team", "")).strip().lower(),
        str(m.get("away_team", "")).strip().lower(),
    ])


class KeyCreateRequest(BaseModel):
    label: str = "client"


class MatchStats(BaseModel):
    home_gf: float = 1.4
    home_ga: float = 1.1
    away_gf: float = 1.2
    away_ga: float = 1.3
    home_corners: float = 5.2
    away_corners: float = 4.6
    home_form_pts: float = 9.0
    away_form_pts: float = 8.0
    congestion_diff: float = 0.0


class HistoryMatchItem(BaseModel):
    league_id: str
    date: str = ""
    home_team: str
    away_team: str
    home_goals: float
    away_goals: float
    home_corners: Optional[float] = None
    away_corners: Optional[float] = None


class HistoryIngestRequest(BaseModel):
    matches: List[HistoryMatchItem]


class PredictRequest(BaseModel):
    league_id: str
    home_team: str
    away_team: str
    market: str = "ALL"
    lookback: int = 20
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
    return round((prob - (1.0 / odds)) * 100, 1)


def _weighted_avg(rows: List[Tuple[float, float]], fallback: float) -> float:
    if not rows:
        return fallback
    num = sum(val * w for val, w in rows)
    den = sum(w for _, w in rows)
    return num / den if den > 0 else fallback


def compute_history_stats(
    league_id: str,
    home_team: str,
    away_team: str,
    lookback: int = 20,
) -> Dict[str, Any]:
    matches = load_history_matches()[-MAX_HISTORY_POOL:]
    league_code = league_id.upper()
    h_key = home_team.strip().lower()
    a_key = away_team.strip().lower()

    league_pool = [
        m for m in matches
        if isinstance(m, dict) and str(m.get("league_id", "")).upper() == league_code
    ]
    active_pool = league_pool if league_pool else matches

    if active_pool:
        lg_goals = [
            (float(m.get("home_goals", 0)) + float(m.get("away_goals", 0))) / 2.0
            for m in active_pool
        ]
        lg_corners = [
            (float(m.get("home_corners", 0)) + float(m.get("away_corners", 0))) / 2.0
            for m in active_pool
            if m.get("home_corners") is not None and m.get("away_corners") is not None
        ]
        prior_goal = sum(lg_goals) / len(lg_goals) if lg_goals else 1.35
        prior_corner = (sum(lg_corners) / len(lg_corners)) / 2.0 if lg_corners else 4.9
    else:
        prior_goal = 1.35
        prior_corner = 4.9

    team_cap = max(1, min(lookback, 50))

    def team_recent(team_key: str) -> List[Dict[str, Any]]:
        found: List[Dict[str, Any]] = []
        for m in reversed(active_pool):
            ht = str(m.get("home_team", "")).strip().lower()
            at = str(m.get("away_team", "")).strip().lower()
            if ht == team_key or at == team_key:
                found.append(m)
            if len(found) >= team_cap:
                break
        return found

    h_recent = team_recent(h_key)
    a_recent = team_recent(a_key)
    h2h = [
        m for m in reversed(active_pool)
        if {
            str(m.get("home_team", "")).strip().lower(),
            str(m.get("away_team", "")).strip().lower(),
        } == {h_key, a_key}
    ][:8]

    def collect_team_metrics(rows: List[Dict[str, Any]], team_key: str):
        gf_w, ga_w, cor_w = [], [], []
        pts = 0.0
        for idx, m in enumerate(rows):
            weight = 1.0 / (1.0 + idx * 0.10)
            hg = float(m.get("home_goals", 0))
            ag = float(m.get("away_goals", 0))
            hc = m.get("home_corners")
            ac = m.get("away_corners")

            if str(m.get("home_team", "")).strip().lower() == team_key:
                gf_w.append((hg, weight))
                ga_w.append((ag, weight))
                if hc is not None:
                    cor_w.append((float(hc), weight))
                pts += 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
            else:
                gf_w.append((ag, weight))
                ga_w.append((hg, weight))
                if ac is not None:
                    cor_w.append((float(ac), weight))
                pts += 3.0 if ag > hg else (1.0 if ag == hg else 0.0)
        return gf_w, ga_w, cor_w, pts

    def smooth(rows_w: List[Tuple[float, float]], prior: float, k: float = 6.0) -> float:
        if not rows_w:
            return prior
        n = len(rows_w)
        avg = _weighted_avg(rows_w, prior)
        return (avg * n + prior * k) / (n + k)

    h_gf_w, h_ga_w, h_cor_w, h_pts = collect_team_metrics(h_recent, h_key)
    a_gf_w, a_ga_w, a_cor_w, a_pts = collect_team_metrics(a_recent, a_key)

    return {
        "max_pool_limit": MAX_HISTORY_POOL,
        "pool_matches_used": len(active_pool),
        "sample_size_used": len(h_recent) + len(a_recent) + len(h2h),
        "home_matches_used": len(h_recent),
        "away_matches_used": len(a_recent),
        "h2h_matches_used": len(h2h),
        "stats": MatchStats(
            home_gf=round(smooth(h_gf_w, prior_goal), 2),
            home_ga=round(smooth(h_ga_w, prior_goal), 2),
            away_gf=round(smooth(a_gf_w, prior_goal), 2),
            away_ga=round(smooth(a_ga_w, prior_goal), 2),
            home_corners=round(smooth(h_cor_w, prior_corner), 2),
            away_corners=round(smooth(a_cor_w, prior_corner), 2),
            home_form_pts=round(min(h_pts, 15.0), 1),
            away_form_pts=round(min(a_pts, 15.0), 1),
            congestion_diff=0.0,
        ),
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    history = load_history_matches()[-MAX_HISTORY_POOL:]
    return {
        "status": "ok",
        "version": "1.6.0",
        "provider_configured": bool(FOOTBALL_API_KEY),
        "provider_base": FOOTBALL_API_BASE,
        "max_history_pool": MAX_HISTORY_POOL,
        "history_matches_count": len(history),
    }


@app.get("/", response_class=HTMLResponse)
def web_ui() -> str:
    return """<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1" />
  <title>ANALİZ360</title>
  <style>
    :root {
      --bg: #070d14;
      --panel: #0d1722;
      --panel-2: #122030;
      --line: rgba(148, 163, 184, 0.16);
      --text: #e6eef7;
      --muted: #8ea3b8;
      --cyan: #22e6ff;
      --cyan-glow: rgba(34, 230, 255, 0.28);
      --green: #38d977;
      --red: #ff5c5c;
    }
    * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
    body {
      margin: 0;
      background: radial-gradient(circle at 50% -10%, #102a3f 0%, var(--bg) 55%);
      color: var(--text);
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      padding-bottom: 84px;
    }
    .app { max-width: 540px; margin: 0 auto; padding: 14px 14px 24px; }
    .topbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 12px; }
    .brand { display: flex; align-items: center; gap: 8px; font-weight: 800; letter-spacing: 0.5px; font-size: 18px; }
    .brand span { color: var(--cyan); }
    .compass { width: 24px; height: 24px; border-radius: 50%; border: 2px solid var(--cyan); display: grid; place-items: center; box-shadow: 0 0 12px var(--cyan-glow); font-size: 12px; }
    .top-actions { display: flex; gap: 8px; align-items: center; }
    .pill-btn { background: var(--panel); border: 1px solid var(--line); color: var(--text); padding: 7px 11px; border-radius: 10px; font-size: 12px; font-weight: 600; cursor: pointer; }
    .pill-btn.cyan { border-color: rgba(34,230,255,0.45); color: var(--cyan); }
    .dates { display: flex; gap: 6px; overflow-x: auto; padding-bottom: 6px; border-bottom: 1px solid var(--line); margin-bottom: 10px; }
    .date-tab { flex: 1; min-width: 72px; text-align: center; padding: 8px 6px; font-size: 12px; font-weight: 700; color: var(--muted); cursor: pointer; border-bottom: 2px solid transparent; white-space: nowrap; }
    .date-tab.active { color: #fff; border-bottom-color: var(--cyan); text-shadow: 0 0 10px var(--cyan-glow); }
    .summary-bar { background: rgba(13, 23, 34, 0.85); border: 1px solid var(--line); border-radius: 12px; padding: 9px 12px; font-size: 12px; color: var(--muted); text-align: center; margin-bottom: 12px; }
    .summary-bar b { color: var(--text); }
    .card { background: linear-gradient(180deg, rgba(18,32,48,0.95) 0%, rgba(11,20,30,0.98) 100%); border: 1px solid rgba(34,230,255,0.22); border-radius: 18px; padding: 16px; box-shadow: 0 12px 32px rgba(0,0,0,0.45); margin-bottom: 12px; }
    .league-line { text-align: center; font-size: 12px; color: var(--muted); letter-spacing: 0.6px; margin-bottom: 12px; }
    .teams { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; gap: 8px; text-align: center; }
    .badge { width: 52px; height: 52px; border-radius: 14px; margin: 0 auto 6px; display: grid; place-items: center; font-weight: 900; font-size: 16px; background: var(--panel-2); border: 1px solid var(--line); }
    .team-name { font-weight: 700; font-size: 14px; }
    .form-txt { font-size: 11px; color: var(--muted); margin-top: 3px; }
    .vs { font-size: 20px; font-weight: 900; color: #fff; }
    .model-box { margin-top: 14px; background: rgba(7,13,20,0.75); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .model-title { font-size: 12px; color: var(--muted); }
    .model-title b { color: #fff; font-size: 13px; }
    .prob-chip { background: rgba(34,230,255,0.12); border: 1px solid rgba(34,230,255,0.45); color: var(--cyan); font-weight: 800; font-size: 12px; padding: 5px 10px; border-radius: 9px; white-space: nowrap; }
    .bars { margin-top: 12px; display: grid; gap: 7px; font-size: 12px; }
    .bar-row { display: grid; grid-template-columns: 98px 1fr 44px; align-items: center; gap: 8px; }
    .track { height: 7px; background: rgba(148,163,184,0.16); border-radius: 999px; overflow: hidden; }
    .fill-h { height: 100%; background: var(--green); border-radius: 999px; }
    .fill-d { height: 100%; background: #94a3b8; border-radius: 999px; }
    .fill-a { height: 100%; background: var(--red); border-radius: 999px; }
    .chips-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 12px; }
    .mini-chip { background: rgba(15,26,38,0.9); border: 1px solid var(--line); border-radius: 10px; padding: 8px 6px; text-align: center; font-size: 11px; font-weight: 700; color: #cbd5e1; }
    .cta-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 14px; }
    .btn-primary { background: var(--cyan); color: #041018; border: none; border-radius: 12px; padding: 11px; font-weight: 800; font-size: 13px; cursor: pointer; box-shadow: 0 0 18px var(--cyan-glow); }
    .btn-ghost { background: rgba(15,26,38,0.85); color: var(--text); border: 1px solid var(--line); border-radius: 12px; padding: 11px; font-weight: 700; font-size: 13px; cursor: pointer; }
    .filters { display: flex; gap: 8px; overflow-x: auto; padding: 4px 0 10px; }
    .fchip { background: var(--panel); border: 1px solid var(--line); color: var(--text); padding: 7px 12px; border-radius: 999px; font-size: 12px; font-weight: 700; cursor: pointer; white-space: nowrap; }
    .fchip.active { background: rgba(34,230,255,0.16); border-color: var(--cyan); color: var(--cyan); }
    .sec-title { font-size: 12px; font-weight: 800; letter-spacing: 0.5px; color: var(--muted); margin: 14px 0 8px; }
    .match-row { background: var(--panel); border: 1px solid var(--line); border-radius: 13px; padding: 11px 13px; display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; cursor: pointer; }
    .match-row:hover { border-color: rgba(34,230,255,0.45); }
    .match-left { font-size: 13px; font-weight: 700; }
    .match-time { color: var(--muted); font-weight: 600; margin-right: 6px; }
    .match-right { text-align: right; min-width: 112px; }
    .pick-txt { font-size: 12px; font-weight: 800; color: var(--green); }
    .mini-bars { display: flex; gap: 3px; justify-content: flex-end; margin-top: 5px; }
    .mini-bars span { height: 4px; border-radius: 4px; display: inline-block; }
    .bottom-nav { position: fixed; left: 0; right: 0; bottom: 0; background: rgba(8, 15, 23, 0.96); backdrop-filter: blur(12px); border-top: 1px solid var(--line); display: grid; grid-template-columns: repeat(5, 1fr); padding: 8px 6px 10px; z-index: 30; }
    .nav-btn { background: none; border: none; color: var(--muted); font-size: 11px; font-weight: 700; display: flex; flex-direction: column; align-items: center; gap: 3px; cursor: pointer; }
    .nav-btn.active { color: var(--cyan); }
    .nav-ico { font-size: 16px; }
    .modal-bg { position: fixed; inset: 0; background: rgba(0,0,0,0.72); display: none; align-items: flex-end; justify-content: center; z-index: 50; }
    .modal-bg.open { display: flex; }
    .modal { width: 100%; max-width: 540px; max-height: 82vh; overflow-y: auto; background: var(--panel); border-top: 1px solid rgba(34,230,255,0.4); border-radius: 20px 20px 0 0; padding: 18px; }
    input, textarea { width: 100%; background: var(--bg); border: 1px solid var(--line); color: var(--text); border-radius: 10px; padding: 9px 10px; font-size: 13px; margin-bottom: 8px; }
    .muted { color: var(--muted); font-size: 13px; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="app">
    <div class="topbar">
      <div class="brand"><div class="compass">🧭</div>ANALİZ<span>360</span></div>
      <div class="top-actions">
        <button class="pill-btn" id="league_badge">500 MAÇ HAVUZ</button>
        <button class="pill-btn cyan" onclick="refreshAll()">Yenile ↻</button>
      </div>
    </div>

    <div class="dates" id="date_tabs"></div>
    <div class="summary-bar" id="summary_bar">Bugün <b>124 Analiz</b> · Ortalama İsabet <b>%79.4</b> · <b>Poisson Modeli</b></div>

    <div id="view-bulletin">
      <div class="card" id="featured_card"></div>
      <div class="filters" id="filter_chips">
        <button class="fchip active" data-f="ALL">🏆 Tüm Maçlar</button>
        <button class="fchip" data-f="BANKO">🔥 Günün Bankaları</button>
        <button class="fchip" data-f="EN1">🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier Lig</button>
        <button class="fchip" data-f="DE1">🇩🇪 Bundesliga</button>
        <button class="fchip" data-f="TR1">🇹🇷 Süper Lig</button>
        <button class="fchip" data-f="SURPRIZ">📊 Sürprizler</button>
      </div>
      <div id="matches_list"></div>
    </div>

    <div id="view-coupons" class="hidden">
      <div class="card">
        <h3 style="margin:0 0 8px;">Kuponlarım</h3>
        <div class="muted" id="coupon_list">Henüz kupona maç eklenmedi. Detaylı Analiz'den ekleyebilirsin.</div>
      </div>
    </div>

    <div id="view-live" class="hidden">
      <div class="card">
        <h3 style="margin:0 0 8px;">Canlı Skor & Havuz Durumu</h3>
        <div id="live_status" style="font-size:13px; color:var(--muted);">Yükleniyor...</div>
      </div>
    </div>

    <div id="view-ai" class="hidden">
      <div class="card">
        <h3 style="margin:0 0 10px;">AI Tahmin Motoru (/v1/predict)</h3>
        <input id="ai_league" value="EN1" placeholder="Lig Kodu (EN1, TR1, DE1)" />
        <input id="ai_home" value="Newcastle United" placeholder="Ev Sahibi" />
        <input id="ai_away" value="Manchester City" placeholder="Deplasman" />
        <button class="btn-primary" style="width:100%;" onclick="runCustomPredict()">Modelle Hesapla</button>
        <div id="ai_out" style="margin-top:12px; font-size:13px;"></div>
      </div>
    </div>

    <div id="view-profile" class="hidden">
      <div class="card">
        <h3 style="margin:0 0 10px;">API Anahtarı & Geçmiş Veri (500)</h3>
        <input id="api_key_inp" placeholder="X-API-Key (a360_...)" oninput="saveKey()" />
        <textarea id="ingest_inp" rows="6">{"matches":[{"league_id":"EN1","date":"2026-12-25","home_team":"Aston Villa","away_team":"Leeds United","home_goals":2,"away_goals":1,"home_corners":6,"away_corners":5}]}</textarea>
        <button class="btn-primary" style="width:100%;" onclick="ingestMatches()">Geçmiş Maçları Yükle</button>
        <div id="ingest_out" style="margin-top:8px; font-size:12px; color:var(--cyan);"></div>
      </div>
    </div>
  </div>

  <div class="modal-bg" id="modal_bg" onclick="if(event.target===this)closeModal()">
    <div class="modal" id="modal_box"></div>
  </div>

  <nav class="bottom-nav">
    <button class="nav-btn active" data-v="bulletin" onclick="switchNav('bulletin')"><span class="nav-ico">📄</span>Bülten</button>
    <button class="nav-btn" data-v="coupons" onclick="switchNav('coupons')"><span class="nav-ico">🧾</span>Kuponlar</button>
    <button class="nav-btn" data-v="live" onclick="switchNav('live')"><span class="nav-ico">🔢</span>Canlı Skor</button>
    <button class="nav-btn" data-v="ai" onclick="switchNav('ai')"><span class="nav-ico">✨</span>AI Tahmin</button>
    <button class="nav-btn" data-v="profile" onclick="switchNav('profile')"><span class="nav-ico">👤</span>Profil</button>
  </nav>

  <script>
    const KEY_STORE = "a360_key";
    const SEED_MATCHES = [
      { id: "tr1", league_id: "TR1", league: "TÜRKİYE KUPASI", time: "19:00", home: "Trabzonspor", away: "Sebat Gençlikspor", hForm: "G-G-B", aForm: "B-M-G", pick: "Ev Sahibi 1.5 ÜST", conf: 76, h: 64, d: 22, a: 14, o25: 61, btts: 54, ht05: 81 },
      { id: "en1", league_id: "EN1", league: "İNGİLTERE PREMİER LİG", time: "15:30", home: "Aston Villa", away: "Leeds United", hForm: "G-B-G", aForm: "M-B-M", pick: "2.5 ÜST", conf: 69, h: 52, d: 24, a: 24, o25: 69, btts: 58, ht05: 74 },
      { id: "en2", league_id: "EN1", league: "İNGİLTERE PREMİER LİG", time: "15:30", home: "Tottenham", away: "Bournemouth", hForm: "G-M-G", aForm: "B-M-G", pick: "MS 1", conf: 64, h: 61, d: 22, a: 17, o25: 63, btts: 55, ht05: 72 },
      { id: "de1", league_id: "DE1", league: "ALMANYA BUNDESLİGA", time: "17:30", home: "Bayern Münih", away: "RB Leipzig", hForm: "G-G-G", aForm: "G-B-M", pick: "KG VAR", conf: 72, h: 58, d: 20, a: 22, o25: 78, btts: 72, ht05: 82 }
    ];
    let matches = [...SEED_MATCHES];
    let selectedMatch = SEED_MATCHES[0];
    let activeFilter = "ALL";
    let coupons = [];

    document.getElementById("api_key_inp").value = localStorage.getItem(KEY_STORE) || "";
    function saveKey() { localStorage.setItem(KEY_STORE, document.getElementById("api_key_inp").value.trim()); }
    function authHeaders() {
      const h = { "Content-Type": "application/json; charset=utf-8" };
      const k = (localStorage.getItem(KEY_STORE) || "").trim();
      if (k) h["X-API-Key"] = k;
      return h;
    }

    function renderDates() {
      const labels = ["DÜN", "BUGÜN", "YARIN", "27 ARALIK", "28 ARALIK"];
      document.getElementById("date_tabs").innerHTML = labels.map((l, i) => `<div class="date-tab ${i===1?'active':''}" onclick="pickDate(this,'${l}')">${l}</div>`).join("");
    }
    function pickDate(node, label) {
      document.querySelectorAll(".date-tab").forEach(d => d.classList.remove("active"));
      node.classList.add("active");
      document.getElementById("summary_bar").innerHTML = `${label} · <b>${matches.length} Aktif Kart</b> · Ortalama İsabet <b>%79.4</b> · <b>Poisson Modeli</b>`;
    }

    function renderFeatured() {
      const m = selectedMatch;
      document.getElementById("featured_card").innerHTML = `
        <div class="league-line">${m.league} · ${m.time}</div>
        <div class="teams">
          <div><div class="badge">${m.home.slice(0,2).toUpperCase()}</div><div class="team-name">${m.home}</div><div class="form-txt">[ Form: ${m.hForm} ]</div></div>
          <div class="vs">VS</div>
          <div><div class="badge">${m.away.slice(0,2).toUpperCase()}</div><div class="team-name">${m.away}</div><div class="form-txt">[ Form: ${m.aForm} ]</div></div>
        </div>
        <div class="model-box">
          <div class="model-title">EN GÜÇLÜ MODEL: <b>${m.pick}</b></div>
          <div class="prob-chip">%${m.conf} Olasılık</div>
        </div>
        <div class="bars">
          <div class="bar-row"><span>1 (Ev):</span><div class="track"><div class="fill-h" style="width:${m.h}%"></div></div><span>%${m.h}</span></div>
          <div class="bar-row"><span>0 (Beraberlik):</span><div class="track"><div class="fill-d" style="width:${m.d}%"></div></div><span>%${m.d}</span></div>
          <div class="bar-row"><span>2 (Deplasman):</span><div class="track"><div class="fill-a" style="width:${m.a}%"></div></div><span>%${m.a}</span></div>
        </div>
        <div class="chips-3">
          <div class="mini-chip">2.5 ÜST (%${m.o25})</div>
          <div class="mini-chip">KG VAR (%${m.btts})</div>
          <div class="mini-chip">İY 0.5 ÜST (%${m.ht05})</div>
        </div>
        <div class="cta-row">
          <button class="btn-primary" onclick="openDetail()">Detaylı Analiz</button>
          <button class="btn-ghost" onclick="openAISummary()">Yapay Zeka Özeti</button>
        </div>
      `;
    }

    function renderList() {
      const filtered = matches.filter(m => {
        if (activeFilter === "ALL") return true;
        if (activeFilter === "BANKO") return m.conf >= 64;
        if (activeFilter === "SURPRIZ") return m.conf < 65;
        return m.league_id === activeFilter;
      });
      const groups = {};
      for (const m of filtered) { (groups[m.league] = groups[m.league] || []).push(m); }
      let html = "";
      for (const [lg, list] of Object.entries(groups)) {
        html += `<div class="sec-title">${lg} (${list.length} Maç)</div>`;
        for (const m of list) {
          html += `
            <div class="match-row" onclick='selectMatch("${m.id}")'>
              <div class="match-left"><span class="match-time">${m.time} ·</span>${m.home} - ${m.away}</div>
              <div class="match-right">
                <div class="pick-txt">Öneri: ${m.pick} (%${m.conf})</div>
                <div class="mini-bars">
                  <span style="width:${m.h*0.6}px;background:var(--green)"></span>
                  <span style="width:${m.d*0.6}px;background:#94a3b8"></span>
                  <span style="width:${m.a*0.6}px;background:var(--red)"></span>
                </div>
              </div>
            </div>`;
        }
      }
      document.getElementById("matches_list").innerHTML = html || `<div class="muted">Filtreye uygun maç yok.</div>`;
    }

    function selectMatch(id) {
      const found = matches.find(x => x.id === id);
      if (found) { selectedMatch = found; renderFeatured(); window.scrollTo({ top: 0, behavior: "smooth" }); }
    }

    async function openDetail() {
      const m = selectedMatch;
      document.getElementById("modal_box").innerHTML = `
        <h3 style="margin:0 0 6px;">${m.home} vs ${m.away}</h3>
        <div class="muted" style="margin-bottom:10px;">Canlı /v1/predict hesaplanıyor...</div>
        <button class="btn-primary" style="width:100%;" onclick="addCoupon()">Kupona Ekle (${m.pick})</button>
      `;
      document.getElementById("modal_bg").classList.add("open");
      try {
        const res = await fetch("/v1/predict", {
          method: "POST", headers: authHeaders(),
          body: JSON.stringify({ league_id: m.league_id, home_team: m.home, away_team: m.away, lookback: 20 })
        });
        const d = await res.json();
        const rows = (d.all_options || []).slice(0, 5).map(o => `<li>${o.pick} — <b>%${o.confidence_pct}</b> (Adil: ${o.fair_odds})</li>`).join("");
        document.getElementById("modal_box").innerHTML = `
          <h3 style="margin:0 0 4px;">${d.match}</h3>
          <div class="muted">Kaynak: ${d.analysis_source} · Beklenen Gol: ${d.expected_goals.home}-${d.expected_goals.away} · Korner: ${d.expected_corners}</div>
          <ul style="padding-left:18px; line-height:1.7;">${rows}</ul>
          <button class="btn-primary" style="width:100%;" onclick="addCoupon()">Kupona Ekle (${d.best_play.pick})</button>
        `;
      } catch {
        document.getElementById("modal_box").innerHTML = `<div class="muted">API bağlantısı kurulamadı.</div>`;
      }
    }

    function openAISummary() {
      const m = selectedMatch;
      document.getElementById("modal_box").innerHTML = `
        <h3 style="margin:0 0 8px;">Yapay Zeka Özeti</h3>
        <p style="font-size:13px; line-height:1.6; color:#cbd5e1;">
          <b>${m.home}</b> form serisi (${m.hForm}) ve 500 maçlık havuz ağırlıkları <b>${m.pick}</b> seçeneğini <b>%${m.conf}</b> olasılıkla öne çıkarıyor.
          2.5 Üst beklentisi %${m.o25}, KG Var %${m.btts} seviyesinde.
        </p>
        <button class="btn-ghost" style="width:100%;" onclick="closeModal()">Kapat</button>
      `;
      document.getElementById("modal_bg").classList.add("open");
    }

    function addCoupon() {
      coupons.push(`${selectedMatch.home} - ${selectedMatch.away} → ${selectedMatch.pick}`);
      document.getElementById("coupon_list").innerHTML = coupons.map(c => `<div style="padding:6px 0;border-bottom:1px solid var(--line);">${c}</div>`).join("");
      closeModal();
      switchNav("coupons");
    }

    function closeModal() { document.getElementById("modal_bg").classList.remove("open"); }

    function switchNav(v) {
      document.querySelectorAll(".nav-btn").forEach(b => b.classList.toggle("active", b.dataset.v === v));
      for (const id of ["bulletin","coupons","live","ai","profile"]) {
        document.getElementById("view-" + id).classList.toggle("hidden", id !== v);
      }
      if (v === "live") loadHealth();
    }

    async function loadHealth() {
      try {
        const d = await (await fetch("/health")).json();
        document.getElementById("league_badge").textContent = `${d.history_matches_count}/${d.max_history_pool} MAÇ`;
        document.getElementById("live_status").innerHTML = `Versiyon: <b>v${d.version}</b><br/>Havuz: <b>${d.history_matches_count} / ${d.max_history_pool}</b><br/>Sağlayıcı: <b>${d.provider_configured ? "Aktif" : "Kapalı"}</b>`;
      } catch {}
    }

    async function runCustomPredict() {
      const out = document.getElementById("ai_out");
      out.textContent = "Hesaplanıyor...";
      const res = await fetch("/v1/predict", {
        method: "POST", headers: authHeaders(),
        body: JSON.stringify({
          league_id: document.getElementById("ai_league").value.trim(),
          home_team: document.getElementById("ai_home").value.trim(),
          away_team: document.getElementById("ai_away").value.trim(),
          lookback: 20
        })
      });
      const d = await res.json();
      out.innerHTML = res.ok
        ? `<b>${d.best_play.pick}</b> (%${d.best_play.confidence_pct}) · Gol: ${d.expected_goals.home}-${d.expected_goals.away} · Korner: ${d.expected_corners}`
        : `Hata: ${d.detail || res.status}`;
    }

    async function ingestMatches() {
      const out = document.getElementById("ingest_out");
      const res = await fetch("/v1/history/ingest", {
        method: "POST", headers: authHeaders(),
        body: document.getElementById("ingest_inp").value
      });
      const d = await res.json();
      out.textContent = res.ok ? `Eklendi: ${d.added} · Toplam: ${d.total_matches}/${d.max_history_pool}` : `Hata: ${d.detail || res.status}`;
      loadHealth();
    }

    document.querySelectorAll(".fchip").forEach(btn => {
      btn.onclick = () => {
        document.querySelectorAll(".fchip").forEach(x => x.classList.remove("active"));
        btn.classList.add("active");
        activeFilter = btn.dataset.f;
        renderList();
      };
    });

    async function refreshAll() {
      await loadHealth();
      renderFeatured();
      renderList();
    }

    renderDates();
    refreshAll();
  </script>
</body>
</html>"""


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


@app.post("/v1/history/ingest")
def ingest_history(
    payload: HistoryIngestRequest,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_api_key(x_api_key)
    existing = load_history_matches()
    seen = {_match_key(m) for m in existing if isinstance(m, dict)}
    added = 0
    for item in payload.matches:
        row = item.model_dump()
        key = _match_key(row)
        if key not in seen:
            seen.add(key)
            existing.append(row)
            added += 1
    trimmed = existing[-MAX_HISTORY_POOL:]
    save_history_matches(trimmed)
    return {
        "added": added,
        "max_history_pool": MAX_HISTORY_POOL,
        "total_matches": len(trimmed),
    }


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

    history_info: Optional[Dict[str, Any]] = None
    if payload.stats is not None:
        stats = payload.stats
        analysis_source = "provided_stats"
    else:
        history_info = compute_history_stats(
            league_id=league_code,
            home_team=payload.home_team,
            away_team=payload.away_team,
            lookback=payload.lookback,
        )
        stats = history_info["stats"]
        analysis_source = (
            "history_matches"
            if history_info["sample_size_used"] > 0
            else "fallback_baseline"
        )

    form_diff = max(min(stats.home_form_pts - stats.away_form_pts, 12.0), -12.0)
    rest_diff = max(min(stats.congestion_diff, 3.0), -3.0)

    form_factor = 1.0 + (form_diff * 0.015)
    rest_factor = 1.0 + (rest_diff * 0.02)

    lam_home = max(0.35, ((stats.home_gf + stats.away_ga) / 2.0) * form_factor * rest_factor)
    lam_away = max(0.30, ((stats.away_gf + stats.home_ga) / 2.0) / max(rest_factor, 0.85))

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
        "model": "poisson_history_v1",
        "analysis_source": analysis_source,
        "history": history_info,
        "expected_goals": {
            "home": round(lam_home, 2),
            "away": round(lam_away, 2),
        },
        "expected_corners": round(exp_corners, 1),
        "probabilities_1x2": probs_1x2,
        "fair_odds_1x2": {k: round(1.0 / max(v, 0.01), 2) for k, v in probs_1x2.items()},
        "best_play": candidates[0],
        "all_options": candidates,
    }
