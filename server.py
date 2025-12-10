import uuid
import base64
from io import BytesIO
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from game_core import (
    MAX_TURNS,
    EMILY_INTRO_LINE,
    initial_state,
    call_judge_llm,
    call_character_llm,
)
from game_core import client as openai_client


SessionId = str


class SessionData(BaseModel):
    state: Dict[str, Any]
    history: List[Dict[str, str]]
    last_emily: str


class StartGameResponse(BaseModel):
    session_id: SessionId
    emily_reply: str
    state: Dict[str, Any]
    outcome: Optional[str]


class AdvanceTurnRequest(BaseModel):
    session_id: SessionId
    user_message: str


class AdvanceTurnResponse(BaseModel):
    emily_reply: str
    state: Dict[str, Any]
    outcome: Optional[str]


class VoiceTurnResponse(BaseModel):
    user_transcript: str
    emily_reply: str
    state: Dict[str, Any]
    outcome: Optional[str]
    audio_base64: str
    audio_mime_type: str


class ResetGameRequest(BaseModel):
    session_id: SessionId


class ResetGameResponse(BaseModel):
    session_id: SessionId
    emily_reply: str
    state: Dict[str, Any]
    outcome: Optional[str]


app = FastAPI(title="Rizz AI Game Backend", version="0.1.0")

# Allow the Vite dev server to call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store. For production, move this to Redis or a database.
_sessions: Dict[SessionId, SessionData] = {}


def _compute_outcome(state: Dict[str, Any]) -> Optional[str]:
    """Return a simple string outcome based on the current state."""
    outcome = state.get("outcome")
    if outcome in {"END_OFFER_CONTACT", "POLITE_DECLINE", "TIME_LIMIT"}:
        return outcome
    return None


def _advance_turn_for_session(session: SessionData, user_text: str) -> AdvanceTurnResponse:
    """Core game turn logic shared by both text and voice endpoints."""
    state = session.state
    history = session.history
    last_emily = session.last_emily

    # 1) Add user message to history
    history.append({"role": "user", "content": user_text})

    # 2) Call judge to update state
    judge_result = call_judge_llm(user_text, last_emily, state)

    # Apply deltas with clamping
    state["comfort_level"] = max(
        0, min(100, state["comfort_level"] + int(judge_result.get("delta_comfort", 0)))
    )
    state["interest_level"] = max(
        0, min(100, state["interest_level"] + int(judge_result.get("delta_interest", 0)))
    )

    boundary_event = judge_result.get("boundary_event", "NONE")
    if boundary_event == "RESPECTED":
        state["boundaries_respected"] += 1
    elif boundary_event == "IGNORED":
        state["boundaries_ignored"] += 1

    state["turns"] += 1

    # Check turn limit before processing judge result
    if state["turns"] >= MAX_TURNS and state.get("outcome") != "END_OFFER_CONTACT":
        state["outcome"] = "TIME_LIMIT"

    end_flag = judge_result.get("end_conversation", "NONE")
    if end_flag == "OFFER_CONTACT":
        state["outcome"] = "END_OFFER_CONTACT"
    elif end_flag == "POLITE_DECLINE":
        state["outcome"] = "POLITE_DECLINE"

    # 3) Call character LLM with updated state
    emily_reply = call_character_llm(history, state)
    history.append({"role": "assistant", "content": emily_reply})
    session.last_emily = emily_reply

    return AdvanceTurnResponse(
        emily_reply=emily_reply,
        state=state,
        outcome=_compute_outcome(state),
    )


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/game/start", response_model=StartGameResponse)
async def start_game() -> StartGameResponse:
    """Create a new game session and return the intro line and initial state."""
    session_id: SessionId = str(uuid.uuid4())

    state = initial_state()
    history: List[Dict[str, str]] = [{"role": "assistant", "content": EMILY_INTRO_LINE}]

    _sessions[session_id] = SessionData(
        state=state,
        history=history,
        last_emily=EMILY_INTRO_LINE,
    )

    return StartGameResponse(
        session_id=session_id,
        emily_reply=EMILY_INTRO_LINE,
        state=state,
        outcome=_compute_outcome(state),
    )


@app.post("/game/advance", response_model=AdvanceTurnResponse)
async def advance_turn(payload: AdvanceTurnRequest) -> AdvanceTurnResponse:
    """Advance the game one turn based on the user's message."""
    session = _sessions.get(payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    user_text = payload.user_message.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="user_message cannot be empty")

    return _advance_turn_for_session(session, user_text)


@app.post("/game/reset", response_model=ResetGameResponse)
async def reset_game(payload: ResetGameRequest) -> ResetGameResponse:
    """Reset an existing session back to the initial state."""
    session = _sessions.get(payload.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    state = initial_state()
    history: List[Dict[str, str]] = [{"role": "assistant", "content": EMILY_INTRO_LINE}]

    session.state = state
    session.history = history
    session.last_emily = EMILY_INTRO_LINE

    return ResetGameResponse(
        session_id=payload.session_id,
        emily_reply=EMILY_INTRO_LINE,
        state=state,
        outcome=_compute_outcome(state),
    )


@app.post("/game/voice_turn", response_model=VoiceTurnResponse)
async def voice_turn(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
) -> VoiceTurnResponse:
    """
    Accept a short audio clip from the user, transcribe it, advance the game,
    and return Emily's reply plus a TTS audio rendering.

    This is used by the web client for the full voice UX.
    """
    session = _sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    # Transcribe with OpenAI (Whisper)
    try:
        audio_file = BytesIO(audio_bytes)
        # FastAPI's UploadFile may not always have a filename; provide a fallback.
        audio_file.name = audio.filename or "audio.webm"

        transcription = openai_client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
            response_format="json",
        )
        user_text = (transcription.text or "").strip()
    except Exception as exc:  # pragma: no cover - network / API dependent
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc

    if not user_text:
        raise HTTPException(status_code=400, detail="Could not understand audio (empty transcript)")

    # Advance the game logic using the shared core function
    turn_result = _advance_turn_for_session(session, user_text)

    # Generate TTS audio for Emily's reply
    try:
        speech = openai_client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=turn_result.emily_reply,
            format="mp3",
        )
        audio_mp3_bytes = speech.read()
        audio_b64 = base64.b64encode(audio_mp3_bytes).decode("ascii")
    except Exception as exc:  # pragma: no cover - network / API dependent
        # Fall back to text-only if TTS fails
        audio_b64 = ""

    return VoiceTurnResponse(
        user_transcript=user_text,
        emily_reply=turn_result.emily_reply,
        state=turn_result.state,
        outcome=turn_result.outcome,
        audio_base64=audio_b64,
        audio_mime_type="audio/mpeg",
    )


# For local dev, you can run:
#   uv run uvicorn server:app --reload
