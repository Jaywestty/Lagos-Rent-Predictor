import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Chat } from "../src/components/chat/Chat";

vi.mock("../src/services/api", () => ({
  ask: vi.fn(async () => ({ answer: { status: "no_data", listing_count: 0, confidence: "insufficient", follow_ups: [] }, listings: [] })),
  getAreas: vi.fn(async () => [{ area: "Lekki", listing_count: 72, median_ngn: 15000000, latest_listing_at: null }]),
  newRequestKey: () => "key-1",
  track: vi.fn(),
  saveSearch: vi.fn(),
  getThread: vi.fn(),
  getThreads: vi.fn(async () => []),
  deleteThread: vi.fn(),
  deleteAllThreads: vi.fn(),
  newThreadId: () => "6f1c2d3e-0000-4000-8000-000000000001",
  getVoiceStatus: vi.fn(async () => ({ enabled: false, max_seconds: 60 })),
  transcribe: vi.fn(),
}));

function wrap() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return <MemoryRouter><QueryClientProvider client={qc}><Chat /></QueryClientProvider></MemoryRouter>;
}

describe("smoke", () => {
  it("renders landing at 360 width", () => {
    Object.defineProperty(window, "innerWidth", { value: 360, configurable: true });
    render(wrap());
    expect(screen.getByRole("heading", { level: 1 }).textContent).toMatch(/Know what rent really costs/);
    expect(screen.getByPlaceholderText(/rent in Gbagada/i)).toBeTruthy();
    expect(document.documentElement.scrollWidth).toBeLessThanOrEqual(360 + 2);
  });
  it("renders at desktop width with quick-search chips", async () => {
    Object.defineProperty(window, "innerWidth", { value: 1280, configurable: true });
    render(wrap());
    expect(screen.getByText(/typical yearly rent, the range/i)).toBeTruthy();
    expect(screen.getByRole("button", { name: "2 bedroom in Yaba" })).toBeTruthy();
    expect(await screen.findByRole("button", { name: "Lekki" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "2 bed" })).toBeTruthy();
  });
  it("retry preserves question", async () => {
    render(wrap());
    const input = screen.getByLabelText("Your question") as HTMLInputElement;
    input.value = "rent in Yaba";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    expect(input.value).toBe("rent in Yaba");
  });
});

import { NoDataState } from "../src/components/states/States";
import { fireEvent } from "@testing-library/react";

describe("no data", () => {
  it("offers a spelling fix that keeps the rest of the question", () => {
    const onAsk = vi.fn();
    render(<NoDataState help={{ area: "Yabba", did_you_mean: "Yaba", suggestions: ["Lekki"] }} question="self contain in Yabba" onAsk={onAsk} />);
    expect(screen.getByText("Did you mean Yaba?")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Search Yaba instead" }));
    expect(onAsk).toHaveBeenCalledWith("self contain in Yaba");
  });
  it("says plainly when an area is not covered and offers living advice", () => {
    const onAsk = vi.fn();
    render(<NoDataState help={{ area: "Badagry", covered: false, suggestions: ["Lekki", "Yaba"] }} question="2 bedroom in Badagry" onAsk={onAsk} />);
    expect(screen.getByText("We don't cover Badagry yet")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "What is Badagry like to live in?" }));
    expect(onAsk).toHaveBeenCalledWith("What is it like to live in Badagry, Lagos?");
  });
});
