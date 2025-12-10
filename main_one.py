import os
import json
import subprocess
from datetime import datetime
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List

from dotenv import load_dotenv

from game_core import (
    MAX_TURNS,
    EMILY_INTRO_LINE,
    initial_state,
    call_judge_llm,
    call_character_llm,
    save_messages_to_json,
    client as openai_client,
)

load_dotenv()


def _advance_turn_cli(
    user_text: str,
    state: Dict[str, Any],
    history: List[Dict[str, str]],
    last_emily: str,
    conversation_file: str,
) -> tuple[Dict[str, Any], List[Dict[str, str]], str, bool]:
    """Shared core turn logic for both text and voice CLI modes."""
    # 1) Add user message to history
    history.append({"role": "user", "content": user_text})

    # Save messages after user input
    save_messages_to_json(history, state, conversation_file)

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
    if state["turns"] >= MAX_TURNS and state["outcome"] != "END_OFFER_CONTACT":
        state["outcome"] = "TIME_LIMIT"

    end_flag = judge_result.get("end_conversation", "NONE")
    if end_flag == "OFFER_CONTACT":
        state["outcome"] = "END_OFFER_CONTACT"
    elif end_flag == "POLITE_DECLINE":
        state["outcome"] = "POLITE_DECLINE"

    # 3) Call character LLM with updated state
    emily_reply = call_character_llm(history, state)
    print(f"Emily: {emily_reply}")
    history.append({"role": "assistant", "content": emily_reply})
    last_emily = emily_reply

    # Save messages after Emily's response
    save_messages_to_json(history, state, conversation_file)

    # 4) If outcome reached, show summary and end
    game_over = False
    if state["outcome"] == "END_OFFER_CONTACT":
        print(
            "\n=== GAME RESULT: Emily agreed to share contact. "
            "You passed her comfort/interest thresholds. ==="
        )
        print(
            "[Tip] You likely had a realistic conversation, showed genuine "
            "interest, and respected her boundaries over time."
        )
        save_messages_to_json(history, state, conversation_file)
        print(f"\n[Conversation saved to: {conversation_file}]")
        game_over = True
    elif state["outcome"] == "POLITE_DECLINE":
        print(
            "\n=== GAME RESULT: Emily ended the conversation without sharing contact. ==="
        )
        print(
            "[Tip] Either she wasn't comfortable yet, or your approach felt "
            "off / too pushy for her."
        )
        save_messages_to_json(history, state, conversation_file)
        print(f"\n[Conversation saved to: {conversation_file}]")
        game_over = True
    elif state["outcome"] == "TIME_LIMIT":
        print(
            f"\n=== GAME RESULT: Time's up! You reached {MAX_TURNS} turns without "
            "getting her contact. ==="
        )
        print(
            "[Tip] You need to build comfort and interest faster, or ask for "
            "contact before the turn limit."
        )
        save_messages_to_json(history, state, conversation_file)
        print(f"\n[Conversation saved to: {conversation_file}]")
        game_over = True

    return state, history, last_emily, game_over


def run_game() -> None:
    """Run the original text-based CLI version of the game."""
    print("=== Library Social Practice Game (Text V1) ===")
    print(
        "Scenario: You see someone (Emily) picking books in the psychology aisle at the library."
    )
    print(
        f"You have {MAX_TURNS} turns to get her contact. "
        "Type as if you're talking to her. Commands: /quit, /reset, /state\n"
    )

    state: Dict[str, Any] = initial_state()
    history: List[Dict[str, str]] = []
    last_emily = ""

    # Initialize conversation log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conversation_file = f"conversation_history_{timestamp}.json"

    # Reserved intro line (short, neutral)
    print(f"Emily: {EMILY_INTRO_LINE}")
    history.append({"role": "assistant", "content": EMILY_INTRO_LINE})
    last_emily = EMILY_INTRO_LINE

    while True:
        user_text = input("\nYou: ").strip()

        if user_text.lower() in ["/quit", "/exit"]:
            save_messages_to_json(history, state, conversation_file)
            print("Exiting game. Bye.")
            print(f"[Conversation saved to: {conversation_file}]")
            break

        if user_text.lower() == "/reset":
            print("\n--- Resetting conversation ---\n")
            state = initial_state()
            history = []
            print(f"Emily: {EMILY_INTRO_LINE}")
            history.append({"role": "assistant", "content": EMILY_INTRO_LINE})
            last_emily = EMILY_INTRO_LINE
            continue

        if user_text.lower() == "/state":
            print("\n[DEBUG STATE]")
            print(json.dumps(state, indent=2))
            continue

        if not user_text:
            continue

        state, history, last_emily, game_over = _advance_turn_cli(
            user_text, state, history, last_emily, conversation_file
        )
        if game_over:
            break


def _speak_emily(text: str) -> None:
    """Use OpenAI TTS + macOS afplay to speak Emily's reply."""
    try:
        speech = openai_client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text,
            format="mp3",
        )
        audio_bytes = speech.read()

        with NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            # On macOS afplay is available by default
            subprocess.run(["afplay", tmp_path], check=False)
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    except Exception as exc:  # pragma: no cover - depends on external binary / API
        print(f"[WARN] Failed to play Emily's voice audio: {exc}")


def run_voice_game() -> None:
    """Run a voice-enhanced CLI where Emily speaks her lines out loud.

    Input is still typed, but replies are voiced using OpenAI TTS.
    """
    print("=== Library Social Practice Game (CLI Voice Agent) ===")
    print(
        "Scenario: You see someone (Emily) picking books in the psychology aisle at the library."
    )
    print(
        f"You have {MAX_TURNS} turns to get her contact. "
        "Type as if you're talking, and Emily will reply with voice.\n"
        "Commands: /quit, /reset, /state\n"
    )

    state: Dict[str, Any] = initial_state()
    history: List[Dict[str, str]] = []
    last_emily = ""

    # Initialize conversation log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conversation_file = f"conversation_history_voice_{timestamp}.json"

    # Intro line
    print(f"Emily: {EMILY_INTRO_LINE}")
    _speak_emily(EMILY_INTRO_LINE)
    history.append({"role": "assistant", "content": EMILY_INTRO_LINE})
    last_emily = EMILY_INTRO_LINE

    while True:
        user_text = input("\nYou (type what you'd say out loud): ").strip()

        if user_text.lower() in ["/quit", "/exit"]:
            save_messages_to_json(history, state, conversation_file)
            print("Exiting game. Bye.")
            print(f"[Conversation saved to: {conversation_file}]")
            break

        if user_text.lower() == "/reset":
            print("\n--- Resetting conversation ---\n")
            state = initial_state()
            history = []
            print(f"Emily: {EMILY_INTRO_LINE}")
            _speak_emily(EMILY_INTRO_LINE)
            history.append({"role": "assistant", "content": EMILY_INTRO_LINE})
            last_emily = EMILY_INTRO_LINE
            continue

        if user_text.lower() == "/state":
            print("\n[DEBUG STATE]")
            print(json.dumps(state, indent=2))
            continue

        if not user_text:
            continue

        state, history, last_emily, game_over = _advance_turn_cli(
            user_text, state, history, last_emily, conversation_file
        )

        # Speak Emily's latest reply (history[-1])
        if history and history[-1]["role"] == "assistant":
            _speak_emily(history[-1]["content"])

        if game_over:
            break


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set the OPENAI_API_KEY environment variable first.")
    else:
        print("Choose mode:")
        print("  1) Text-only CLI")
        print("  2) Voice agent speaks using OpenAI TTS")
        choice = input("Enter 1 or 2 (default: 1): ").strip() or "1"
        if choice == "2":
            run_voice_game()
        else:
            run_game()

# TODO:
  # finalize the game and get it fully working <-- test thoroughly and ensure solid + fast (good for video)
  # proceed to next steps from there
