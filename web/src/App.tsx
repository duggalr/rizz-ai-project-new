import React, { FormEvent, useRef, useState } from "react";

interface GameState {
  scene: string;
  comfort_level: number;
  interest_level: number;
  boundaries_ignored: number;
  boundaries_respected: number;
  turns: number;
  outcome: string | null;
  [key: string]: unknown;
}

interface Message {
  id: string;
  role: "emily" | "system";
  content: string;
}

const App: React.FC = () => {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [state, setState] = useState<GameState | null>(null);
  const [isListening, setIsListening] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [mode, setMode] = useState<"voice" | "text">("voice");
  const [textInput, setTextInput] = useState("");

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);

  const sendVoiceTurn = async (audioBlob: Blob) => {
    if (!sessionId) return;
    try {
      setIsProcessing(true);
      const formData = new FormData();
      formData.append("session_id", sessionId);
      formData.append("audio", audioBlob, "user-input.webm");

      const res = await fetch("http://localhost:8000/game/voice_turn", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        console.error("Voice turn failed", await res.text());
        return;
      }
      const data = await res.json();

      console.log("voice_turn response", {
        hasAudio: !!data.audio_base64,
        audioMime: data.audio_mime_type,
        audioLength: data.audio_base64 ? data.audio_base64.length : 0,
      });

      setState(data.state);
      setMessages((prev) => [
        ...prev,
        {
          id: `user-${Date.now()}`,
          role: "system",
          content: data.user_transcript ?? "[unrecognized speech]",
        },
        {
          id: `emily-${Date.now()}`,
          role: "emily",
          content: data.emily_reply,
        },
      ]);

      if (data.audio_base64) {
        try {
          const byteChars = atob(data.audio_base64);
          const byteNumbers = new Array(byteChars.length);
          for (let i = 0; i < byteChars.length; i += 1) {
            byteNumbers[i] = byteChars.charCodeAt(i);
          }
          const byteArray = new Uint8Array(byteNumbers);
          const audioBlob = new Blob([byteArray], {
            type: data.audio_mime_type || "audio/mpeg",
          });
          const audioUrl = URL.createObjectURL(audioBlob);
          const audio = new Audio(audioUrl);
          console.log("Playing audio from server", {
            url: audioUrl,
            size: audioBlob.size,
          });
          audio.play().catch((err) => {
            console.error("Failed to play audio", err);
          });
        } catch (err) {
          console.error("Failed to decode audio", err);
        }
      } else if (typeof window !== "undefined" && "speechSynthesis" in window) {
        // Fallback: use the browser's built-in TTS so the interaction is still speech-to-speech
        try {
          const utterance = new SpeechSynthesisUtterance(data.emily_reply);
          utterance.lang = "en-US";
          utterance.rate = 1.0;
          window.speechSynthesis.cancel();
          window.speechSynthesis.speak(utterance);
          console.log("Using browser speechSynthesis fallback");
        } catch (err) {
          console.error("Failed to use speechSynthesis fallback", err);
        }
      }
    } catch (err) {
      console.error("Error during voice turn", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream, { mimeType: "audio/webm" });

      audioChunksRef.current = [];
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = async () => {
        const blob = new Blob(audioChunksRef.current, { type: "audio/webm" });
        stream.getTracks().forEach((track) => track.stop());
        setIsListening(false);
        if (blob.size > 0) {
          await sendVoiceTurn(blob);
        }
      };

      mediaRecorder.start();
      setIsListening(true);
    } catch (err) {
      console.error("Failed to start microphone", err);
      setIsListening(false);
    }
  };

  const stopRecording = () => {
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
  };

  const handleMicClick = async () => {
    if (isProcessing) return;

    if (!sessionId) {
      // Voice-only UX: on first tap, we can implicitly start a session.
      await startSession();
    }

    if (!isListening) {
      await startRecording();
    } else {
      stopRecording();
    }
  };

  const handleTextSend = async () => {
    if (isProcessing) return;
    const userText = textInput.trim();
    if (!userText) return;

    try {
      setIsProcessing(true);

      let currentSessionId = sessionId;

      // If there's no active session yet, start one and show Emily's intro line.
      if (!currentSessionId) {
        const resStart = await fetch("http://localhost:8000/game/start", {
          method: "POST",
        });
        if (!resStart.ok) {
          console.error("Failed to start session for text chat", await resStart.text());
          return;
        }
        const dataStart = await resStart.json();
        currentSessionId = dataStart.session_id as string;
        setSessionId(currentSessionId);
        setState(dataStart.state);
        setMessages([
          {
            id: "intro",
            role: "emily",
            content: dataStart.emily_reply,
          },
        ]);
      }

      const res = await fetch("http://localhost:8000/game/advance", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: currentSessionId,
          user_message: userText,
        }),
      });

      if (!res.ok) {
        console.error("Text advance failed", await res.text());
        return;
      }

      const data = await res.json();
      setState(data.state);
      setMessages((prev) => [
        ...prev,
        {
          id: `user-${Date.now()}`,
          role: "system",
          content: userText,
        },
        {
          id: `emily-${Date.now()}`,
          role: "emily",
          content: data.emily_reply,
        },
      ]);

      setTextInput("");
    } catch (err) {
      console.error("Failed to send text message", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const handleTextFormSubmit = async (e: FormEvent) => {
    e.preventDefault();
    await handleTextSend();
  };

  const startSession = async () => {
    try {
      setIsProcessing(true);
      const res = await fetch("http://localhost:8000/game/start", {
        method: "POST",
      });
      const data = await res.json();
      setSessionId(data.session_id);
      setState(data.state);
      setMessages([
        {
          id: "intro",
          role: "emily",
          content: data.emily_reply,
        },
      ]);
    } catch (err) {
      console.error("Failed to start session", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const resetSession = async () => {
    if (!sessionId) return;
    try {
      setIsProcessing(true);
      const res = await fetch("http://localhost:8000/game/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
      const data = await res.json();
      setState(data.state);
      setMessages([
        {
          id: "intro",
          role: "emily",
          content: data.emily_reply,
        },
      ]);
    } catch (err) {
      console.error("Failed to reset session", err);
    } finally {
      setIsProcessing(false);
    }
  };

  const outcomeLabel = state?.outcome ?? null;

  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950 text-slate-50">
      <div className="w-full max-w-3xl px-4 py-6 flex flex-col gap-6">
        <header className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-semibold tracking-tight">rizz_ai</h1>
            <p className="text-sm text-slate-400">
              Library social practice game · voice only
            </p>
          </div>
          <button
            type="button"
            onClick={resetSession}
            disabled={!sessionId || isProcessing}
            className="text-xs rounded-full border border-slate-700 px-3 py-1 text-slate-300 hover:border-slate-500 disabled:opacity-40"
          >
            Reset game
          </button>
        </header>

        <main className="flex flex-col gap-6 rounded-3xl border border-slate-800 bg-slate-900/60 p-4 shadow-xl shadow-slate-950/60">
          {/* Mode tabs: Voice game vs Text chat */}
          <div className="flex items-center gap-2 border-b border-slate-800 pb-2 text-xs">
            <button
              type="button"
              onClick={() => setMode("voice")}
              className={`rounded-full px-3 py-1 ${
                mode === "voice"
                  ? "bg-slate-100 text-slate-900"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              Voice game
            </button>
            <button
              type="button"
              onClick={() => setMode("text")}
              className={`rounded-full px-3 py-1 ${
                mode === "text"
                  ? "bg-slate-100 text-slate-900"
                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              Text chat
            </button>
          </div>
          <section className="flex flex-col gap-2 text-sm text-slate-300">
            <div className="flex items-center justify-between">
              <span className="uppercase tracking-[0.2em] text-[0.65rem] text-slate-500">
                Emily · library aisle
              </span>
              {state && (
                <span className="text-xs text-slate-500">
                  Turn {state.turns} / {12}
                </span>
              )}
            </div>
            {outcomeLabel && (
              <div className="mt-1 rounded-2xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-slate-200">
                Game over: {outcomeLabel}
              </div>
            )}
          </section>

          <section className="h-64 overflow-y-auto rounded-2xl border border-slate-800/70 bg-slate-950/40 p-3 space-y-3 text-sm">
            {messages.length === 0 ? (
              <p className="text-slate-500 text-xs">
                Tap the mic to wake Emily and start a new game.
              </p>
            ) : (
              messages.map((m) => (
                <div
                  key={m.id}
                  className="flex justify-start"
                >
                  <div className="max-w-[80%] rounded-2xl bg-slate-800 px-3 py-2 text-slate-50 text-sm shadow-sm shadow-slate-950/40">
                    {m.content}
                  </div>
                </div>
              ))
            )}
          </section>

          {mode === "voice" ? (
            <section className="flex flex-col items-center gap-3 pt-2">
              <button
                type="button"
                onClick={handleMicClick}
                disabled={isProcessing}
                className={`relative flex h-20 w-20 items-center justify-center rounded-full border border-slate-700 bg-slate-900 text-slate-50 shadow-lg shadow-slate-950/60 transition-all duration-200 ${
                  isListening
                    ? "scale-105 border-emerald-400/80 bg-emerald-500/10 shadow-emerald-500/40"
                    : "hover:scale-105 hover:border-slate-500"
                } ${isProcessing ? "opacity-60" : ""}`}
              >
                <div
                  className={`absolute h-16 w-16 rounded-full blur-md transition-opacity duration-200 ${
                    isListening ? "bg-emerald-500/40 opacity-100" : "opacity-0"
                  }`}
                />
                <span className="relative text-sm font-medium">
                  {isProcessing
                    ? "Thinking"
                    : isListening
                    ? "Listening"
                    : sessionId
                    ? "Speak"
                    : "Tap to start"}
                </span>
              </button>
              <p className="text-[0.65rem] uppercase tracking-[0.2em] text-slate-500">
                Voice only · no typing
              </p>
            </section>
          ) : (
            <section className="flex flex-col gap-2 pt-2">
              <form
                onSubmit={handleTextFormSubmit}
                className="flex items-center gap-2"
              >
                <input
                  type="text"
                  value={textInput}
                  onChange={(e) => setTextInput(e.target.value)}
                  disabled={isProcessing}
                  placeholder={
                    sessionId
                      ? "Type what you'd say to Emily..."
                      : "Type to start a new game..."
                  }
                  className="flex-1 rounded-full border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-slate-50 placeholder:text-slate-500 focus:border-slate-400 focus:outline-none"
                />
                <button
                  type="submit"
                  disabled={isProcessing || !textInput.trim()}
                  className="rounded-full bg-slate-100 px-4 py-2 text-xs font-medium text-slate-900 disabled:opacity-40"
                >
                  {isProcessing ? "Sending..." : "Send"}
                </button>
              </form>
              <p className="text-[0.65rem] uppercase tracking-[0.2em] text-slate-500">
                Text only · no mic
              </p>
            </section>
          )}
        </main>
      </div>
    </div>
  );
};

export default App;
