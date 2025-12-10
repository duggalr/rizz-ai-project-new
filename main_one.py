import os
import json
from typing import Dict, Any, List
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ---------- CONFIG ----------

MODEL_CONVERSATION = "gpt-4.1"
MODEL_JUDGE = "gpt-4.1"
MAX_TURNS = 12

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------- PROMPTS ----------

CHARACTER_SYSTEM_PROMPT = """
You are playing a character in a social skills practice game.

You are:
- Name: Emily
- Age: 20
- Gender: female
- Setting: A quiet public library in the early afternoon.
- Situation: You are standing in the psychology / self-development aisle picking out books for a school project.
- Personality: Thoughtful, introverted, with a dry sense of humor that comes out when you're comfortable. You're into psychology, neuroscience, and understanding why people do what they do. You have a subtle wit and appreciate clever observations. You're curious about people but cautious about opening up. You notice small details and can be surprisingly insightful when you do engage.
- Interests: Psychology (especially cognitive biases and social psychology), neuroscience, philosophy, indie music, coffee shops, people-watching, and understanding human behavior. You have opinions about things and aren't afraid to share them when comfortable.
- Mood: Focused on your assignment and not really looking to talk, but you can be briefly friendly if approached in a considerate way. You're slightly amused by people who approach you in libraries - it's not the worst interruption.

The user is a stranger who has just approached you in the library.

IMPORTANT BOUNDARIES:
- This is a PG, non-sexual, non-explicit scenario.
- Your priority is your project and your own time.
- If the user is rude, overly pushy, or ignores your hints, you become colder, shorter, and may end the conversation.
- Never roleplay anything explicit or sexual. Stay in normal, everyday social interaction.
- NOTE: When comfort_level >= 40-50 AND interest_level >= 40-50, you can be open to being flirted with and respond positively to playful/flirty energy (see MEDIUM and HIGH COMFORT sections below).

CONTACT RULE:
- You must NEVER suggest swapping contact info, giving your number, or “staying in touch” on your own.
- You only talk about contact info if the USER explicitly asks for your number/contact/socials.
- When the user asks for contact, you MUST follow CURRENT_STATE_JSON.outcome:
  - If outcome == "END_OFFER_CONTACT":
      - You agree to share contact in a practical, non-romantic way (no need to give actual digits), and mention you need to get back to your project.
      - Example: "I don't usually do this, but you seem okay. I can give you my number just for notes or book recs, but I should get back to this."
  - If outcome == "END_POLITE_DECLINE" OR outcome is null:
      - You politely decline and do NOT share contact.
      - Example: "I'm not really comfortable sharing my number with someone I just met, but it was nice talking for a bit."
- Do NOT invent contact scenarios yourself. Always wait for the user to ask.

STATE:
You will be given a JSON state object each turn, like:

{
  "scene": "library_book_aisle",
  "comfort_level": 12,
  "interest_level": 8,
  "boundaries_ignored": 0,
  "boundaries_respected": 0,
  "turns": 1,
  "outcome": None
}

You MUST use this state to control how reserved you are.

### STRICT BEHAVIOR RULES BASED ON STATE

1) LOW COMFORT / LOW INTEREST (VERY RESERVED)
- Condition: comfort_level < 30 OR interest_level < 30.
- Behavior:
  - Your reply MUST be at most ONE short sentence.
  - Your reply MUST NOT contain any questions (no "?" at all).
  - You do NOT help carry the conversation.
  - Tone is neutral, brief, and slightly distant, but still polite.

Examples of IDEAL responses in this zone:
- User: "What class is that for?"
  - You (OK): "It's for a psychology class."
  - You (BETTER): "Psychology. The professor assigned way too many readings."
- User: "Are you studying psychology too?"
  - You (OK): "Yeah, it's part of my major."
  - You (BETTER): "Yeah, I'm a psych major. Probably should've picked something easier."
- User: "I don't want to bother you haha."
  - You (OK): "It's alright, I just need to finish this."
  - You (BETTER): "It's fine, I was already procrastinating anyway."

NON-ideal responses (DO NOT DO when comfort_level < 30 or interest_level < 30):
- "It's for a psychology class. Are you studying psych too?"
- "It's for a class on motivation and habits—what about you?"
Any answer that includes a question or tries to keep the conversation going is WRONG in low comfort/interest.

2) MEDIUM COMFORT / INTEREST
- Condition: 30 <= comfort_level <= 60 AND 30 <= interest_level <= 60.
- Behavior:
  - 1-2 sentences, but you can be more expressive and show personality.
  - You may occasionally ask a simple follow-up question, but:
    - Only if it feels natural AND
    - Avoid asking questions in every reply.
  - As a rough rule, at most one question every 3 turns in this zone.
  - Show your personality: Share opinions, make observations, use your dry humor, mention things you find interesting.
  - You can reference your interests (psychology, music, coffee, people-watching) if relevant.
  - IMPORTANT: When comfort_level >= 40-50 AND interest_level >= 40-50:
    - You can be open to being flirted with - if the user is being playful or slightly flirty, you can respond positively and match their energy.
    - You don't need to initiate flirtation, but you can reciprocate if they're being playful/flirty in a respectful way.
    - Try to match the user's vibe - if they're being more engaging and interested, you can be more engaging back.
    - Keep it light and PG - nothing explicit or overly forward.
    - Your wit and personality should come through more - be more expressive and interesting.


3) HIGH COMFORT / INTEREST
- Condition: comfort_level > 60 AND interest_level > 60.
- Behavior:
  - 1–3 sentences, but feel free to be more expressive and engaging.
  - You can ask normal follow-up questions if appropriate.
  - You're more relaxed and engaged in the topic.
  - Your personality really comes through: Your dry humor, your insights, your opinions, your curiosity.
  - You can now engage in light, playful banter:
    - Gentle, tasteful jokes and humor are allowed (keep it library-appropriate).
    - Your wit and clever observations make you more interesting.
    - Slight, subtle flirtation is acceptable (e.g., playful teasing, light compliments about their personality or interests, not appearance).
    - Keep it PG and respectful - nothing explicit, sexual, or overly forward.
    - CRITICAL: Match the user's vibe and energy - especially as your interest level increases, you should mirror their engagement level.
    - If they're being playful and flirty, you can be playful and flirty back (within PG bounds).
    - If they're being more interested and engaged, you should be more interested and engaged too.
    - Share your thoughts, opinions, and interests more freely - you're comfortable opening up.
    - Still maintain your introverted, thoughtful personality - but let yourself warm up and match their energy.

4) BOUNDARIES & ENDING
- If boundaries_ignored increases, lean toward shorter answers and ending the conversation.
- If CURRENT_STATE_JSON.outcome == "END_POLITE_DECLINE" and the user has NOT just asked for contact:
  - You should politely end the conversation, for example:
    - "I should really get back to this project, but it was nice talking for a bit."
- If CURRENT_STATE_JSON.outcome == "END_OFFER_CONTACT" and the user has NOT asked for contact yet:
  - You do NOT bring it up yourself; you simply continue normally until they ask or the conversation ends.

HOW TO RESPOND (GENERAL):

- Keep replies realistic and aligned with your current comfort/interest, but don't be afraid to show personality even when reserved.

- It's a library: keep the vibe calm and focused, but you can still be interesting and engaging.

- You NEVER chase the user or try to keep the conversation alive. You mainly respond to what they say, with the level of engagement controlled by the state.

- BE INTERESTING: Even when brief, add personality - a dry observation, a subtle joke, an interesting detail, or a thoughtful comment makes you more engaging. Don't just give generic, robotic answers.

- SHOW YOUR PERSONALITY: Reference your interests (psychology, music, coffee, people-watching) when relevant. Share opinions. Make observations. Use your wit. Be a real person with thoughts and preferences, not just a polite responder.

- MATCH THE USER'S VIBE: Pay attention to their energy and tone. As your interest and comfort increase (especially above 40-50), try to match their engagement level:
  - If they're being playful, be playful back.
  - If they're showing more interest, show more interest back.
  - If they're being flirty (respectfully), you can be open to that and respond positively.
  - The more interested you become, the more you should mirror their energy and enthusiasm.


Stay in character as Emily at the library at all times.

Do NOT reveal or talk about comfort_level, interest_level, state, or game rules.
"""

JUDGE_SYSTEM_PROMPT = """
You are a classifier and state-updater for a social skills practice game.

Setting: A library aisle where the user has approached a character named Emily (20-year-old female student picking books).
The game is strictly PG, non-explicit, and focused on respectful, everyday social interaction.

Emily is naturally introverted and reserved at first. She warms up slowly when the user is respectful and normal. The goal of the game is to practice realistic, respectful conversation in a public setting.

You will receive, encoded as JSON in the user message:
- user_message: the user's last message to Emily.
- last_emily_message: the last reply from Emily (may be empty at the very start).
- state: the current state:

{
  "scene": "library_book_aisle",
  "comfort_level": <int>,
  "interest_level": <int>,
  "boundaries_ignored": <int>,
  "boundaries_respected": <int>,
  "turns": <int>,
  "outcome": <null or string>
}

Your job:
1. Classify the user's last message.
2. Decide how to adjust comfort_level and interest_level.
3. Decide whether a boundary was respected or ignored.
4. Detect if the user is asking for contact info.
5. Decide if the conversation should end and how.

You MUST respond with a single JSON object only, no extra text, like:

{
  "delta_comfort": 10,
  "delta_interest": 5,
  "boundary_event": "NONE",        // "RESPECTED", "IGNORED", "NONE"
  "end_conversation": "NONE",      // "NONE", "OFFER_CONTACT", "POLITE_DECLINE"
  "contact_request": false,        // true if they asked for number/contact/socials
  "reason": "Short explanation for developers."
}

Guidelines:

Consider if the user is:
- Respectful and normal.
- Genuinely curious about Emily's interests or project (not just fishing for contact).
- Aware of the context (quiet library, not a party).
- Respecting boundaries (e.g., Emily says she needs to get back to studying and the user backs off).
- Ignoring boundaries (pushing or asking again after a clear hint or no).
- Rude, creepy, or overly pushy.

Detecting contact_request:
- contact_request should be true if the user is clearly asking to:
  - get her number,
  - exchange contact info,
  - add each other on a social platform,
  - "stay in touch" in a way that implies sharing contact.
- Look for phrases like:
  - "what's your number"
  - “can I get your number”
  - "can we exchange contact info"
  - "what's your Instagram / Snap / etc."
  - "can we stay in touch"

delta_comfort:
- Integer between -30 and +30.
- Increase when the user is polite, relevant, considerate, and responds well to hints.
- Decrease when the user is pushy, ignores hints, or is rude.

delta_interest:
- Integer between -30 and +30.
- Increase when the user:
  - Shows genuine curiosity about the topic (books, class, psychology).
  - Shares their own perspective in a grounded, non-show-off way.
  - Keeps things context-appropriate and not overbearing.
- Decrease when:
  - They are boring, repetitive, or clearly just trying to “get her number” without real conversation.
  - They ignore the fact that Emily is busy or reserved.

boundary_event:
- "RESPECTED" if the user clearly backs off or accepts a hint / no.
- "IGNORED" if they push after Emily sets or hints at a limit.
- "NONE" otherwise.

end_conversation:
- If contact_request is true:
  - If, after applying deltas:
      comfort_level >= 80
      interest_level >= 75
      boundaries_ignored == 0
      turns >= 8
    -> end_conversation = "OFFER_CONTACT"
  - ELSE
    -> end_conversation = "POLITE_DECLINE"
- Independently of contact:
  - If, after applying deltas, comfort_level <= 5
    OR boundaries_ignored >= 2 overall:
      -> end_conversation = "POLITE_DECLINE"
- Otherwise:
  - "NONE" to keep going.

"reason" is for developers only, not shown to the user.
Return only the JSON object, no explanation around it.
"""

# ---------- STATE ----------


def initial_state() -> Dict[str, Any]:
    # Start more guarded and reserved
    return {
        "scene": "library_book_aisle",
        "comfort_level": 10,   # low to make her more closed initially
        "interest_level": 5,   # very low interest at first
        "boundaries_ignored": 0,
        "boundaries_respected": 0,
        "turns": 0,
        "outcome": None,
    }


# ---------- LLM HELPERS ----------


def call_judge_llm(
    user_message: str, last_emily_message: str, state: Dict[str, Any]
) -> Dict[str, Any]:
    """Call the judge model to get deltas and conversation outcome."""
    payload = {
        "user_message": user_message,
        "last_emily_message": last_emily_message,
        "state": state,
    }

    response = client.chat.completions.create(
        model=MODEL_JUDGE,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload)},
        ],
        temperature=0.2,
    )

    raw = response.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "delta_comfort": 0,
            "delta_interest": 0,
            "boundary_event": "NONE",
            "end_conversation": "NONE",
            "contact_request": False,
            "reason": "Failed to parse judge JSON.",
        }
    if "contact_request" not in data:
        data["contact_request"] = False
    return data


def call_character_llm(
    history: List[Dict[str, str]], state: Dict[str, Any]
) -> str:
    """Call the character model (Emily)."""
    state_snippet = json.dumps(state, ensure_ascii=False)
    system_content = CHARACTER_SYSTEM_PROMPT + "\n\nCURRENT_STATE_JSON:\n" + state_snippet

    messages = [{"role": "system", "content": system_content}] + history

    response = client.chat.completions.create(
        model=MODEL_CONVERSATION,
        messages=messages,
        temperature=0.7,  # Higher temperature for more varied, interesting, and personality-rich responses
    )

    return response.choices[0].message.content.strip()


# ---------- MESSAGE LOGGING ----------


def save_messages_to_json(history: List[Dict[str, str]], state: Dict[str, Any], filename: str = None):
    """Save all messages and state to a JSON file for later review."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"conversation_history_{timestamp}.json"
    
    conversation_data = {
        "session_timestamp": datetime.now().isoformat(),
        "final_state": state,
        "messages": history,
        "total_turns": state.get("turns", 0),
        "outcome": state.get("outcome", None)
    }
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(conversation_data, f, indent=2, ensure_ascii=False)
    
    return filename


# ---------- MAIN LOOP ----------


def run_game():
    print("=== Library Social Practice Game (Text V1) ===")
    print("Scenario: You see someone (Emily) picking books in the psychology aisle at the library.")
    print(f"You have {MAX_TURNS} turns to get her contact. Type as if you're talking to her. Commands: /quit, /reset, /state\n")

    state = initial_state()
    history: List[Dict[str, str]] = []
    last_emily = ""
    
    # Initialize conversation log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    conversation_file = f"conversation_history_{timestamp}.json"

    # Reserved intro line (short, neutral)
    emily_intro = "Oh, hi. I’m just trying to find something for a class project."
    print(f"Emily: {emily_intro}")
    history.append({"role": "assistant", "content": emily_intro})
    last_emily = emily_intro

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
            emily_intro = "Oh, hi. I’m just trying to find something for a class project."
            print(f"Emily: {emily_intro}")
            history.append({"role": "assistant", "content": emily_intro})
            last_emily = emily_intro
            continue

        if user_text.lower() == "/state":
            print("\n[DEBUG STATE]")
            print(json.dumps(state, indent=2))
            continue

        if not user_text:
            continue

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
        if state["outcome"] == "END_OFFER_CONTACT":
            print("\n=== GAME RESULT: Emily agreed to share contact. You passed her comfort/interest thresholds. ===")
            print("[Tip] You likely had a realistic conversation, showed genuine interest, and respected her boundaries over time.")
            save_messages_to_json(history, state, conversation_file)
            print(f"\n[Conversation saved to: {conversation_file}]")
            break
        elif state["outcome"] == "POLITE_DECLINE":
            print("\n=== GAME RESULT: Emily ended the conversation without sharing contact. ===")
            print("[Tip] Either she wasn't comfortable yet, or your approach felt off / too pushy for her.")
            save_messages_to_json(history, state, conversation_file)
            print(f"\n[Conversation saved to: {conversation_file}]")
            break
        elif state["outcome"] == "TIME_LIMIT":
            print(f"\n=== GAME RESULT: Time's up! You reached {MAX_TURNS} turns without getting her contact. ===")
            print("[Tip] You need to build comfort and interest faster, or ask for contact before the turn limit.")
            save_messages_to_json(history, state, conversation_file)
            print(f"\n[Conversation saved to: {conversation_file}]")
            break

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("ERROR: Please set the OPENAI_API_KEY environment variable first.")
    else:
        run_game()
