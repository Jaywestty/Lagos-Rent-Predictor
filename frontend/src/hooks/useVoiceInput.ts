import { useCallback, useEffect, useRef, useState } from "react";
import type React from "react";
import { transcribe } from "../services/api";

/** idle → starting (waiting for the mic) → recording (button held) → idle once released. */
export type VoicePhase = "idle" | "starting" | "recording";
export type VoiceNotice = { text: string; tone: "error" | "hint" };

// Opus first: small files on mobile data. iOS Safari only records audio/mp4.
const MIME_TYPES = ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/mp4"];
const BITS_PER_SECOND = 24_000; // ~90 KB for 30 seconds, plenty for speech
const MIN_MS = 600;
const CANCEL_DISTANCE = 70; // px the finger moves away (left or up) to arm cancel
const HOLD_HINT = "Hold the mic while you talk, then let go to send.";

export function voiceSupported(): boolean {
  return typeof window !== "undefined" && typeof window.MediaRecorder !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia);
}

function pickMimeType(): string | undefined {
  return MIME_TYPES.find((t) => window.MediaRecorder.isTypeSupported?.(t));
}

function micError(err: unknown): string {
  const name = (err as { name?: string })?.name;
  if (name === "NotAllowedError" || name === "SecurityError") return "Microphone access is blocked. Allow it in your browser settings, or type your question.";
  if (name === "NotFoundError" || name === "OverconstrainedError") return "No microphone found. Type your question instead.";
  return "Couldn't start the microphone. Type your question instead.";
}

// A short buzz on start and send, on phones that support it (Chrome refuses it before any real tap).
const buzz = (ms: number) => {
  if (navigator.userActivation && !navigator.userActivation.hasBeenActive) return;
  try { navigator.vibrate?.(ms); } catch { /* not supported */ }
};

type Options = {
  maxSeconds?: number;
  disabled?: boolean;
  /** Called the moment the button is released with a usable recording; resolves to the transcript. */
  onSend: (seconds: number, transcript: Promise<string>) => void;
};

/**
 * Hold-to-talk voice notes. Press and hold the mic to record, let go to send, slide away to cancel.
 * Space or Enter held on the focused button works the same way; Escape cancels.
 * While recording, the live input level is written to the CSS variable --level (0 to 1) on meterRef,
 * so the meter animates without re-rendering the chat.
 */
export function useVoiceInput({ maxSeconds = 60, disabled = false, onSend }: Options) {
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [seconds, setSeconds] = useState(0);
  const [cancelArmed, setCancelArmed] = useState(false);
  const [notice, setNotice] = useState<VoiceNotice | null>(null);
  const meterRef = useRef<HTMLElement | null>(null);

  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const audioCtx = useRef<AudioContext | null>(null);
  const frame = useRef<number | null>(null);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);
  const holding = useRef(false);
  const cancelled = useRef(false);
  const armed = useRef(false);
  const startedAt = useRef(0);
  const origin = useRef<{ x: number; y: number } | null>(null);
  const phaseRef = useRef<VoicePhase>("idle");
  const onSendRef = useRef(onSend);
  onSendRef.current = onSend;

  const go = useCallback((p: VoicePhase) => { phaseRef.current = p; setPhase(p); }, []);
  const arm = useCallback((on: boolean) => { armed.current = on; setCancelArmed(on); }, []);

  // A hint fades by itself; an error stays until the next try.
  useEffect(() => {
    if (notice?.tone !== "hint") return;
    const t = setTimeout(() => setNotice(null), 4000);
    return () => clearTimeout(t);
  }, [notice]);

  const release = useCallback(() => {
    if (timer.current) clearInterval(timer.current);
    timer.current = null;
    if (frame.current != null) cancelAnimationFrame(frame.current);
    frame.current = null;
    audioCtx.current?.close().catch(() => undefined);
    audioCtx.current = null;
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    meterRef.current?.style.setProperty("--level", "0");
  }, []);

  const finish = useCallback((send: boolean) => {
    holding.current = false;
    cancelled.current = !send;
    if (recorder.current?.state === "recording") recorder.current.stop();
  }, []);

  useEffect(() => () => {
    cancelled.current = true;
    if (recorder.current?.state === "recording") recorder.current.stop();
    release();
  }, [release]);

  // Leaving the app mid-recording (switching tabs, a call coming in) cancels rather than sends.
  useEffect(() => {
    if (phase !== "recording") return;
    const away = () => { if (document.hidden) finish(false); };
    document.addEventListener("visibilitychange", away);
    return () => document.removeEventListener("visibilitychange", away);
  }, [phase, finish]);

  const startMeter = useCallback((media: MediaStream) => {
    const Ctx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctx) return;
    try {
      const ctx = new Ctx();
      // Some browsers start audio paused until the page has been tapped; the press counts.
      if (ctx.state === "suspended") ctx.resume().catch(() => undefined);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      ctx.createMediaStreamSource(media).connect(analyser);
      audioCtx.current = ctx;
      const data = new Uint8Array(analyser.fftSize);
      let level = 0;
      const tick = () => {
        analyser.getByteTimeDomainData(data);
        let sum = 0;
        for (const v of data) sum += ((v - 128) / 128) ** 2;
        const rms = Math.sqrt(sum / data.length);
        level = level * 0.6 + Math.min(1, rms * 5) * 0.4; // smooth so the bars don't flicker
        meterRef.current?.style.setProperty("--level", level.toFixed(3));
        frame.current = requestAnimationFrame(tick);
      };
      tick();
    } catch {
      /* the meter is decoration; recording still works without it */
    }
  }, []);

  const press = useCallback(async () => {
    if (disabled || phaseRef.current !== "idle") return;
    holding.current = true;
    cancelled.current = false;
    arm(false);
    setNotice(null);
    go("starting");
    let media: MediaStream;
    try {
      media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
    } catch (err) {
      holding.current = false;
      go("idle");
      setNotice({ text: micError(err), tone: "error" });
      return;
    }
    // Let go while the browser was asking for permission, or a quick tap: nothing to record.
    if (!holding.current) {
      media.getTracks().forEach((t) => t.stop());
      go("idle");
      if (!cancelled.current) setNotice({ text: HOLD_HINT, tone: "hint" });
      return;
    }
    stream.current = media;
    const mimeType = pickMimeType();
    let rec: MediaRecorder;
    try {
      rec = new MediaRecorder(media, { ...(mimeType ? { mimeType } : {}), audioBitsPerSecond: BITS_PER_SECOND });
    } catch (err) {
      release();
      go("idle");
      setNotice({ text: micError(err), tone: "error" });
      return;
    }
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      release();
      arm(false);
      go("idle");
      const ms = Date.now() - startedAt.current;
      if (cancelled.current) return;
      if (ms < MIN_MS) {
        setNotice({ text: HOLD_HINT, tone: "hint" });
        return;
      }
      buzz(10);
      const audio = new Blob(chunks, { type: rec.mimeType || mimeType || "audio/webm" });
      const transcript = transcribe(audio).then(({ text }) => {
        if (!text) throw new Error("Didn't catch that. Hold the mic and try again, or type your question.");
        return text;
      });
      transcript.catch((err: Error) => setNotice({ text: err.message || "Voice isn't working right now. Please type your question.", tone: "error" }));
      onSendRef.current(Math.max(1, Math.round(ms / 1000)), transcript);
    };
    recorder.current = rec;
    startedAt.current = Date.now();
    setSeconds(0);
    rec.start();
    go("recording");
    buzz(15);
    startMeter(media);
    timer.current = setInterval(() => {
      const s = Math.floor((Date.now() - startedAt.current) / 1000);
      setSeconds(s);
      if (s >= maxSeconds) finish(true); // time's up: send what we have
    }, 200);
  }, [disabled, maxSeconds, arm, go, release, finish, startMeter]);

  const letGo = useCallback(() => {
    if (!holding.current) return;
    holding.current = false;
    if (phaseRef.current === "recording") finish(!armed.current);
    // Still "starting": press() sees holding=false once the mic opens and shows the hint.
  }, [finish]);

  const cancel = useCallback(() => {
    if (!holding.current && phaseRef.current !== "recording") return;
    holding.current = false;
    cancelled.current = true;
    if (phaseRef.current === "recording") finish(false);
  }, [finish]);

  const buttonProps = {
    onPointerDown: (e: React.PointerEvent<HTMLButtonElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* not supported */ }
      origin.current = { x: e.clientX, y: e.clientY };
      void press();
    },
    onPointerMove: (e: React.PointerEvent<HTMLButtonElement>) => {
      if (!origin.current || !holding.current) return;
      const away = Math.max(origin.current.x - e.clientX, origin.current.y - e.clientY);
      if ((away > CANCEL_DISTANCE) !== armed.current) arm(away > CANCEL_DISTANCE);
    },
    onPointerUp: () => { origin.current = null; letGo(); },
    onPointerCancel: () => { origin.current = null; cancel(); },
    onKeyDown: (e: React.KeyboardEvent<HTMLButtonElement>) => {
      if (e.key === "Escape") { cancel(); return; }
      if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); void press(); }
    },
    onKeyUp: (e: React.KeyboardEvent<HTMLButtonElement>) => {
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); letGo(); }
    },
    onContextMenu: (e: React.MouseEvent) => e.preventDefault(), // long-press menu on phones
  };

  return { phase, seconds, cancelArmed, notice, meterRef, buttonProps, cancel, clearNotice: () => setNotice(null) };
}
