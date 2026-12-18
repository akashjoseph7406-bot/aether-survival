"""FastAPI backend for Aether Survival with optional Gemini AI Event Director."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from google import genai
except ImportError:  # pragma: no cover - optional runtime fallback
    genai = None  # type: ignore[assignment]

logger = logging.getLogger("aether_survival")
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")

EffectType = Literal[
    "aether_storm",
    "supply_drop",
    "rift_surge",
    "auric_blessing",
    "ember_chill",
]


class DirectorRequest(BaseModel):
    """Snapshot of the player's current survival state sent to the Event Director."""

    day: int = Field(ge=1, le=9999)
    time_of_day: Literal["dawn", "day", "dusk", "night"] = "day"
    hp: int = Field(ge=0, le=200)
    stamina: int = Field(ge=0, le=200)
    warmth: int = Field(ge=0, le=200)
    wood: int = Field(ge=0, le=99999)
    stone: int = Field(ge=0, le=99999)
    aether: int = Field(ge=0, le=99999)
    turrets: int = Field(ge=0, le=999)
    kills: int = Field(ge=0, le=99999)
    biome: str = Field(default="Verdant Glade", max_length=64)
    recent_events: list[str] = Field(default_factory=list, max_length=6)


class ResourceBonus(BaseModel):
    """Clamped resource delta applied by a director event."""

    wood: int = Field(default=0, ge=-5, le=12)
    stone: int = Field(default=0, ge=-5, le=12)
    aether: int = Field(default=0, ge=-5, le=10)


class DirectorEvent(BaseModel):
    """Normalized world event returned to the game client."""

    title: str = Field(min_length=2, max_length=64)
    narrative: str = Field(min_length=4, max_length=260)
    effect_type: EffectType
    hazard_multiplier: float = Field(default=1.0, ge=0.7, le=1.8)
    resource_bonus: ResourceBonus = Field(default_factory=ResourceBonus)
    heal: int = Field(default=0, ge=-15, le=25)
    source: Literal["gemini", "procedural"] = "procedural"


class ScoreSubmission(BaseModel):
    """Payload for recording a completed survival run."""

    callsign: str = Field(min_length=1, max_length=24)
    score: int = Field(ge=0, le=10_000_000)
    days_survived: int = Field(ge=1, le=9999)
    kills: int = Field(ge=0, le=999999)
    cause: str = Field(default="Claimed by the Rift", max_length=64)


class LeaderboardEntry(ScoreSubmission):
    """Persisted leaderboard row."""

    id: int
    created_at: str


PROCEDURAL_DECK: tuple[dict[str, object], ...] = (
    {
        "title": "Auric Supply Cache",
        "narrative": "A fractured sky-pod drifts down through the canopy, spilling salvaged timber and charged crystals.",
        "effect_type": "supply_drop",
        "hazard_multiplier": 0.95,
        "resource_bonus": {"wood": 6, "stone": 4, "aether": 3},
        "heal": 8,
    },
    {
        "title": "Violet Rift Surge",
        "narrative": "The horizon splits with violet lightning as shadow stalkers surge faster toward your beacon.",
        "effect_type": "rift_surge",
        "hazard_multiplier": 1.45,
        "resource_bonus": {"wood": 0, "stone": 2, "aether": 5},
        "heal": 0,
    },
    {
        "title": "Aether Resonance Storm",
        "narrative": "Static mist blankets the valleyâ€”weapons hum louder, yet every footstep draws hungry wisps.",
        "effect_type": "aether_storm",
        "hazard_multiplier": 1.3,
        "resource_bonus": {"wood": 2, "stone": 2, "aether": 4},
        "heal": -5,
    },
    {
        "title": "Sanctuary Aurora",
        "narrative": "Warm golden filaments sweep overhead, mending fractured armor and calming the rift.",
        "effect_type": "auric_blessing",
        "hazard_multiplier": 0.8,
        "resource_bonus": {"wood": 3, "stone": 3, "aether": 2},
        "heal": 18,
    },
    {
        "title": "Ember-Frost Squall",
        "narrative": "A sudden obsidian gale chills the air; keep near campfires while scavenging exposed slate.",
        "effect_type": "ember_chill",
        "hazard_multiplier": 1.15,
        "resource_bonus": {"wood": 4, "stone": 6, "aether": 1},
        "heal": -6,
    },
)


class LeaderboardStore:
    """Thread-safe SQLite leaderboard with automatic in-memory fallback."""

    def __init__(self, db_path: str) -> None:
        self._lock = threading.Lock()
        self._db_path = db_path
        self._memory: list[LeaderboardEntry] = []
        self._use_memory = False
        self._init_db()

    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS leaderboard (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        callsign TEXT NOT NULL,
                        score INTEGER NOT NULL,
                        days_survived INTEGER NOT NULL,
                        kills INTEGER NOT NULL,
                        cause TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
        except OSError as exc:
            logger.warning("SQLite unavailable (%s); using in-memory leaderboard.", exc)
            self._use_memory = True

    def add_entry(self, payload: ScoreSubmission) -> LeaderboardEntry:
        """Insert a new survival run and return the saved record."""
        clean_callsign = payload.callsign.strip() or "Wanderer"
        clean_cause = payload.cause.strip() or "Claimed by the Rift"
        created_at = datetime.now(timezone.utc).isoformat()

        with self._lock:
            if self._use_memory:
                entry = LeaderboardEntry(
                    id=len(self._memory) + 1,
                    callsign=clean_callsign,
                    score=payload.score,
                    days_survived=payload.days_survived,
                    kills=payload.kills,
                    cause=clean_cause,
                    created_at=created_at,
                )
                self._memory.append(entry)
                return entry

            with sqlite3.connect(self._db_path) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO leaderboard (callsign, score, days_survived, kills, cause, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_callsign,
                        payload.score,
                        payload.days_survived,
                        payload.kills,
                        clean_cause,
                        created_at,
                    ),
                )
                conn.commit()
                row_id = int(cursor.lastrowid or 0)
            return LeaderboardEntry(
                id=row_id,
                callsign=clean_callsign,
                score=payload.score,
                days_survived=payload.days_survived,
                kills=payload.kills,
                cause=clean_cause,
                created_at=created_at,
            )

    def top_entries(self, limit: int = 10) -> list[LeaderboardEntry]:
        """Fetch top survival runs ordered by score descending."""
        bounded_limit = max(1, min(limit, 50))
        with self._lock:
            if self._use_memory:
                ranked = sorted(
                    self._memory,
                    key=lambda item: (item.score, item.days_survived, item.kills),
                    reverse=True,
                )
                return ranked[:bounded_limit]

            with sqlite3.connect(self._db_path) as conn:
                rows = conn.execute(
                    """
                    SELECT id, callsign, score, days_survived, kills, cause, created_at
                    FROM leaderboard
                    ORDER BY score DESC, days_survived DESC, kills DESC
                    LIMIT ?
                    """,
                    (bounded_limit,),
                ).fetchall()
            return [
                LeaderboardEntry(
                    id=row[0],
                    callsign=row[1],
                    score=row[2],
                    days_survived=row[3],
                    kills=row[4],
                    cause=row[5],
                    created_at=row[6],
                )
                for row in rows
            ]


def _has_gemini_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _clamp_int(value: object, low: int, high: int, default: int = 0) -> int:
    try:
        return max(low, min(high, int(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _clamp_float(value: object, low: float, high: float, default: float = 1.0) -> float:
    try:
        return round(max(low, min(high, float(value))), 2)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _extract_json_object(raw_text: str) -> dict[str, object]:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from Gemini Event Director.")
    return data


def _build_procedural_event(state: DirectorRequest) -> DirectorEvent:
    """Select and tailor a balanced offline event based on current survival pressure."""
    candidates = [
        card for card in PROCEDURAL_DECK if card["title"] not in state.recent_events
    ] or list(PROCEDURAL_DECK)

    # Bias toward mercy if the survivor is critically low on HP.
    if state.hp <= 30:
        mercy = [c for c in candidates if c["effect_type"] in ("auric_blessing", "supply_drop")]
        if mercy:
            candidates = mercy

    chosen = dict(random.choice(candidates))
    bonus_raw = chosen.get("resource_bonus", {})
    bonus = ResourceBonus(
        wood=_clamp_int(bonus_raw.get("wood") if isinstance(bonus_raw, dict) else 0, -5, 12),
        stone=_clamp_int(bonus_raw.get("stone") if isinstance(bonus_raw, dict) else 0, -5, 12),
        aether=_clamp_int(bonus_raw.get("aether") if isinstance(bonus_raw, dict) else 0, -5, 10),
    )
    return DirectorEvent(
        title=str(chosen["title"]),
        narrative=str(chosen["narrative"]),
        effect_type=chosen["effect_type"],  # type: ignore[arg-type]
        hazard_multiplier=_clamp_float(chosen.get("hazard_multiplier"), 0.7, 1.8, 1.0),
        resource_bonus=bonus,
        heal=_clamp_int(chosen.get("heal"), -15, 25, 0),
        source="procedural",
    )


def _generate_gemini_event(state: DirectorRequest) -> DirectorEvent:
    """Query Gemini Interactions API for a tailored dynamic survival event."""
    if genai is None or not _has_gemini_key():
        return _build_procedural_event(state)

    system_instruction = (
        "You are the Aether Event Director for a 2D arcane wilderness survival game. "
        "Respond ONLY with a valid JSON object matching these exact keys:\n"
        '{\n'
        '  "title": "2-4 word evocative event title",\n'
        '  "narrative": "1-2 vivid sentences reacting to the survivor state (max 220 chars)",\n'
        '  "effect_type": "one of: aether_storm | supply_drop | rift_surge | auric_blessing | ember_chill",\n'
        '  "hazard_multiplier": number between 0.75 and 1.75,\n'
        '  "resource_bonus": {"wood": int -2..10, "stone": int -2..10, "aether": int -2..8},\n'
        '  "heal": int between -12 and 22\n'
        "}\n"
        "Avoid repeating titles in recent_events. Balance tension: help desperate players slightly, "
        "challenge fortified players with turrets."
    )
    prompt = json.dumps(state.model_dump(), separators=(",", ":"))

    try:
        client = genai.Client(http_options={"timeout": 12_000})
        interaction = client.interactions.create(
            model=GEMINI_MODEL,
            system_instruction=system_instruction,
            input=prompt,
            store=False,
        )
        raw_output = interaction.output_text or ""
        parsed = _extract_json_object(raw_output)

        valid_effects = {
            "aether_storm",
            "supply_drop",
            "rift_surge",
            "auric_blessing",
            "ember_chill",
        }
        effect_type = str(parsed.get("effect_type", "aether_storm"))
        if effect_type not in valid_effects:
            effect_type = "aether_storm"

        rb = parsed.get("resource_bonus")
        rb_dict = rb if isinstance(rb, dict) else {}

        return DirectorEvent(
            title=str(parsed.get("title", "Aether Disturbance"))[:64],
            narrative=str(parsed.get("narrative", "The rift shifts around your camp."))[:260],
            effect_type=effect_type,  # type: ignore[arg-type]
            hazard_multiplier=_clamp_float(parsed.get("hazard_multiplier"), 0.7, 1.8, 1.0),
            resource_bonus=ResourceBonus(
                wood=_clamp_int(rb_dict.get("wood"), -5, 12, 0),
                stone=_clamp_int(rb_dict.get("stone"), -5, 12, 0),
                aether=_clamp_int(rb_dict.get("aether"), -5, 10, 0),
            ),
            heal=_clamp_int(parsed.get("heal"), -15, 25, 0),
            source="gemini",
        )
    except Exception as exc:  # pragma: no cover - network/SDK resilience
        logger.warning("Gemini Event Director fallback triggered: %s", exc)
        return _build_procedural_event(state)


default_db = os.path.join(tempfile.gettempdir(), "aether_survival_leaderboard.db")
leaderboard_store = LeaderboardStore(os.getenv("LEADERBOARD_DB", default_db))

app = FastAPI(title="Aether Survival", version="1.0.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page HTML5 Canvas game client."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Client bundle missing.")
    return FileResponse(index_file)


@app.get("/healthz")
def healthz() -> dict[str, object]:
    """Liveness and AI readiness check for Cloud Run."""
    return {
        "status": "ok",
        "ai_enabled": bool(genai is not None and _has_gemini_key()),
        "model": GEMINI_MODEL,
    }


@app.get("/api/config")
def get_config() -> dict[str, object]:
    """Expose runtime capability flags to the frontend HUD."""
    return {
        "ai_enabled": bool(genai is not None and _has_gemini_key()),
        "model": GEMINI_MODEL,
        "director_mode": "gemini" if (genai is not None and _has_gemini_key()) else "procedural",
    }


@app.post("/api/ai/director", response_model=DirectorEvent)
def invoke_director(payload: DirectorRequest) -> DirectorEvent:
    """Generate a dynamic survival event via Gemini or procedural fallback."""
    return _generate_gemini_event(payload)


@app.get("/api/leaderboard", response_model=list[LeaderboardEntry])
def list_leaderboard(limit: int = 10) -> list[LeaderboardEntry]:
    """Return top survivor runs."""
    return leaderboard_store.top_entries(limit=limit)


@app.post("/api/leaderboard", response_model=LeaderboardEntry, status_code=201)
def submit_score(payload: ScoreSubmission) -> LeaderboardEntry:
    """Record a completed survival run."""
    return leaderboard_store.add_entry(payload)

@app.get("/dragon", response_class=HTMLResponse)
async def dragon_game():
    return FileResponse("static/dragon.html")


@app.get("/offline", response_class=HTMLResponse)
async def offline_dragon():
    return FileResponse("static/offline-dragon.html")

@app.exception_handler(404)
async def custom_404_handler(request, exc):
    return FileResponse("static/offline-dragon.html", status_code=404)
