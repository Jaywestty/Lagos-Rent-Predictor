import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Chat } from "../src/components/chat/Chat";
import { ask, getVoiceStatus, transcribe } from "../src/services/api";

vi.mock("../src/services/api", () => ({
  ask: vi.fn(async () => ({ answer: { status: "no_data", listing_count: 0, confidence: "insufficient", follow_ups: [] }, listings: [], advice: null })),
  getAreas: vi.fn(async () => []),
  newRequestKey: () => `key-${Math.random()}`,
  track: vi.fn(),
  saveSearch: vi.fn(),
  getThread: vi.fn(),
  getThreads: vi.fn(async () => []),
  deleteThread: vi.fn(),
  deleteAllThreads: vi.fn(),
  newThreadId: () => "6f1c2d3e-0000-4000-8000-000000000001",
  getVoiceStatus: vi.fn(async () => ({ enabled: true, max_seconds: 60 })),
  transcribe: vi.fn(async () => ({ text: "2 bedroom in Yaba", duration_s: 2 })),
}));

/** Just enough of MediaRecorder for the hook: start, stop, one chunk of data. */
class FakeRecorder {
  static isTypeSupported = (t: string) => t.startsWith("audio/webm");
  state = "inactive";
  mimeType: string;
  ondataavailable: ((e: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;
  constructor(_stream: unknown, opts?: { mimeType?: string }) { this.mimeType = opts?.mimeType || "audio/webm"; }
  start() { this.state = "recording"; }
  stop() {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob([new Uint8Array(4000)], { type: this.mimeType }) });
    this.onstop?.();
  }
}

const track = { stop: vi.fn() };
let now = 1_000_000;

function wrap() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return <MemoryRouter><QueryClientProvider client={qc}><Chat /></QueryClientProvider></MemoryRouter>;
}

async function mic() {
  return screen.findByRole("button", { name: "Hold to talk" }, { timeout: 4000 });
}

async function hold(button: HTMLElement, x = 300, y = 300) {
  await act(async () => { fireEvent.pointerDown(button, { button: 0, pointerId: 1, clientX: x, clientY: y }); });
}

async function letGo(button: HTMLElement, afterMs = 1500) {
  now += afterMs;
  await act(async () => { fireEvent.pointerUp(button, { pointerId: 1 }); });
}

describe("hold-to-talk voice input", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.spyOn(Date, "now").mockImplementation(() => now);
    vi.stubGlobal("MediaRecorder", FakeRecorder);
    Element.prototype.scrollIntoView = vi.fn(); // jsdom has no layout
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true, value: { getUserMedia: vi.fn(async () => ({ getTracks: () => [track] })) },
    });
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("records while held and asks the question as soon as it is released", async () => {
    render(wrap());
    const button = await mic();
    await hold(button);
    expect(screen.getByText("‹ Slide to cancel")).toBeTruthy();
    expect(button.getAttribute("aria-pressed")).toBe("true");

    await letGo(button);
    await waitFor(() => expect(vi.mocked(ask)).toHaveBeenCalledWith("2 bedroom in Yaba", expect.any(String), expect.any(String)), { timeout: 4000 });
    expect((await screen.findAllByText("2 bedroom in Yaba")).some((el) => el.closest("li"))).toBe(true); // the question bubble, no review box
    expect(vi.mocked(transcribe).mock.calls[0][0].type).toBe("audio/webm;codecs=opus");
    expect(track.stop).toHaveBeenCalled(); // the microphone is released
  });

  it("shows the voice note in the chat while its words are on the way", async () => {
    let finish: (v: { text: string; duration_s: number }) => void = () => undefined;
    vi.mocked(transcribe).mockImplementationOnce(() => new Promise((r) => { finish = r; }));
    render(wrap());
    const button = await mic();
    await hold(button);
    await letGo(button, 4200);
    expect(await screen.findByText("Voice note · 0:04")).toBeTruthy();
    expect(screen.getByText("Turning your voice note into text...")).toBeTruthy();
    expect(vi.mocked(ask)).not.toHaveBeenCalled();
    await act(async () => { finish({ text: "rent in Ikeja", duration_s: 4.2 }); });
    expect((await screen.findAllByText("rent in Ikeja")).some((el) => el.closest("li"))).toBe(true);
    expect(vi.mocked(ask)).toHaveBeenCalledWith("rent in Ikeja", expect.any(String), expect.any(String));
  });

  it("sliding away and letting go cancels", async () => {
    render(wrap());
    const button = await mic();
    await hold(button, 300, 300);
    await act(async () => { fireEvent.pointerMove(button, { pointerId: 1, clientX: 180, clientY: 300 }); });
    expect(screen.getByText("Release to cancel")).toBeTruthy();
    await letGo(button);
    expect(vi.mocked(transcribe)).not.toHaveBeenCalled();
    expect(screen.queryByText(/Voice note/)).toBeNull();
  });

  it("a quick tap explains how to use it instead of sending", async () => {
    render(wrap());
    const button = await mic();
    await hold(button);
    await letGo(button, 200);
    expect(vi.mocked(transcribe)).not.toHaveBeenCalled();
    expect((await screen.findAllByText(/Hold the mic while you talk/)).length).toBeGreaterThan(0);
  });

  it("nothing heard: no question is asked and the user is told", async () => {
    vi.mocked(transcribe).mockResolvedValueOnce({ text: "", duration_s: 1 });
    render(wrap());
    const button = await mic();
    await hold(button);
    await letGo(button);
    expect((await screen.findAllByText(/Didn't catch that/)).length).toBeGreaterThan(0);
    expect(vi.mocked(ask)).not.toHaveBeenCalled();
    expect(screen.queryByText(/Voice note/)).toBeNull();
  });

  it("works from the keyboard: hold Space, let go to send", async () => {
    render(wrap());
    const button = await mic();
    await act(async () => { fireEvent.keyDown(button, { key: " " }); });
    expect(button.getAttribute("aria-pressed")).toBe("true");
    now += 1500;
    await act(async () => { fireEvent.keyUp(button, { key: " " }); });
    await waitFor(() => expect(vi.mocked(ask)).toHaveBeenCalled(), { timeout: 4000 });
  });

  it("explains a blocked microphone", async () => {
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia: vi.fn(async () => { throw Object.assign(new Error("denied"), { name: "NotAllowedError" }); }) },
    });
    render(wrap());
    await hold(await mic());
    expect((await screen.findAllByText(/Microphone access is blocked/)).length).toBeGreaterThan(0);
  });

  it("hides the mic when the server has voice turned off", async () => {
    vi.mocked(getVoiceStatus).mockResolvedValueOnce({ enabled: false, max_seconds: 60 });
    render(wrap());
    await waitFor(() => expect(vi.mocked(getVoiceStatus)).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: "Hold to talk" })).toBeNull();
  });
});
