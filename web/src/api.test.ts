import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, askQuestion, clearCache, describeError, getStories, getStory } from "./api";
import { matchRoute } from "./router";

function respond(status: number, body: unknown, statusText = "") {
  return vi.fn(async () =>
    new Response(typeof body === "string" ? body : JSON.stringify(body), { status, statusText }),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  clearCache();
});

describe("api", () => {
  it("calls the proxied endpoints", async () => {
    const fetchMock = respond(200, []);
    vi.stubGlobal("fetch", fetchMock);
    await getStories();
    await getStory("50793379");
    await askQuestion("What is viral?");
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    expect(calls.map(([url]) => url)).toEqual(["/api/stories", "/api/stories/50793379", "/api/ask"]);
    expect(calls[2][1].method).toBe("POST");
    expect(JSON.parse(calls[2][1].body as string)).toEqual({ question: "What is viral?" });
  });

  it("fetches the story list once, but retries after a failure", async () => {
    const failing = respond(503, { detail: "no predictions yet: run the daily job (make score-new)" });
    vi.stubGlobal("fetch", failing);
    await expect(getStories()).rejects.toMatchObject({ status: 503 });
    const working = respond(200, [{ id: "1" }]);
    vi.stubGlobal("fetch", working);
    await getStories();
    await getStories();
    expect(working).toHaveBeenCalledTimes(1);
  });

  it("carries FastAPI's detail on errors, and copes with a bare 500", async () => {
    vi.stubGlobal("fetch", respond(404, { detail: "story nope is not scored" }));
    await expect(getStory("nope")).rejects.toEqual(new ApiError(404, "story nope is not scored"));

    vi.stubGlobal("fetch", respond(500, "Internal Server Error", "Internal Server Error"));
    const error = await askQuestion("q").catch((e: unknown) => e);
    expect(error).toMatchObject({ status: 500, message: "Internal Server Error" });
    expect(describeError(error)).toBe("The API answered 500 (Internal Server Error).");
  });

  it("reports an unreachable API as status 0", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const error = await getStory("1").catch((e: unknown) => e);
    expect(error).toMatchObject({ status: 0 });
    expect(describeError(error)).toBe("Could not reach the API. Is it running?");
  });

  it("explains each status in a sentence", () => {
    expect(describeError(new ApiError(502, "OpenRouter returned no answer"))).toMatch(/answering service failed/);
    expect(describeError(new ApiError(503, "no predictions yet: run the daily job (make score-new)"))).toBe(
      "No data yet: no predictions yet: run the daily job (make score-new).",
    );
    expect(describeError(new Error("x"))).toBe("Something went wrong.");
  });
});

describe("routes", () => {
  it("maps paths to views", () => {
    expect(matchRoute("/")).toEqual({ name: "predict" });
    expect(matchRoute("/how-it-works")).toEqual({ name: "how" });
    expect(matchRoute("/how-it-works/")).toEqual({ name: "how" });
    expect(matchRoute("/ask")).toEqual({ name: "ask" });
    expect(matchRoute("/story/50793379")).toEqual({ name: "story", id: "50793379" });
    expect(matchRoute("/story/")).toEqual({ name: "notFound" });
    expect(matchRoute("/elsewhere")).toEqual({ name: "notFound" });
  });
});
