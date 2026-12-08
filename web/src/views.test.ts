import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import askFixture from "./__fixtures__/ask.json";
import storiesFixture from "./__fixtures__/stories.json";
import storyFixture from "./__fixtures__/story.json";
import * as api from "./api";
import * as router from "./router";
import type { AskResponse, StoryDetail, StorySummary } from "./types";
import { SUGGESTED_QUESTIONS, askHref, askView, resetAskState } from "./views/ask";
import type { ViewContext } from "./views/context";
import { PAGE_SIZE, storiesView } from "./views/stories";
import { ordinal, scoreRank, storyView } from "./views/story";

const stories = storiesFixture as StorySummary[];
const story = storyFixture as StoryDetail;
const answer = askFixture as AskResponse;
const NOW = 1_796_640_000_000;

function context(search = "", signal = new AbortController().signal): ViewContext {
  return { query: new URLSearchParams(search), signal, now: NOW, setTitle: vi.fn() };
}

const flush = () => new Promise((resolve) => setTimeout(resolve, 0));
const texts = (root: ParentNode, selector: string) =>
  [...root.querySelectorAll(selector)].map((node) => node.textContent?.trim());

let main: HTMLElement;
beforeEach(() => {
  main = document.createElement("main");
  document.body.replaceChildren(main);
  vi.spyOn(api, "getStories").mockResolvedValue(stories);
  vi.spyOn(api, "getStory").mockResolvedValue(story);
});
afterEach(() => {
  vi.restoreAllMocks();
  resetAskState();
});

describe("front page", () => {
  it("lists the newest stories, 30 a page, each title opening its story page", async () => {
    await storiesView(main, context());
    const items = main.querySelectorAll(".item");
    expect(items).toHaveLength(PAGE_SIZE);
    expect(texts(main, ".rank").slice(0, 2)).toEqual(["1", "2"]);
    const first = items[0];
    expect(first.querySelector(".titleline > a")?.getAttribute("href")).toBe(`/story/${stories[0].id}`);
    expect(first.querySelector(".titleline > a")?.textContent).toBe(stories[0].title);
    const site = first.querySelector<HTMLAnchorElement>(".sitebit a");
    expect(site?.textContent).toBe("probelab.io");
    expect(site?.getAttribute("href")).toBe(stories[0].url);
    expect(site?.target).toBe("_blank");
    expect(first.querySelector(".subtext")?.textContent).toBe("1 point·29 minutes ago·HN ↗");
    expect(first.querySelector(".score")?.textContent).toBe("0.29");
    expect(main.querySelector(".lede")?.textContent).toBe("63 stories · 24 viral · up to Mon 7 Dec 10:10 UTC");
    expect(main.querySelector(".segmented .active")?.textContent).toBe("Newest");
    expect(main.querySelector<HTMLAnchorElement>(".pager a")?.getAttribute("href")).toBe("/?p=2");
  });

  it("continues the ranks on the next page", async () => {
    await storiesView(main, context("p=3"));
    expect(texts(main, ".rank")).toEqual(["61", "62", "63"]);
    expect(main.querySelector(".pager a")).toBeNull();
    expect(main.querySelector(".pager")?.textContent).toBe("Page 3 of 3");
  });

  it("filters to viral stories and tags them", async () => {
    await storiesView(main, context("view=viral"));
    const items = main.querySelectorAll(".item");
    expect(items).toHaveLength(24);
    expect([...items].every((item) => item.querySelector(".tag"))).toBe(true);
    expect(main.querySelector(".segmented .active")?.textContent).toBe("Viral");
  });

  it("sorts by model score for 'likeliest'", async () => {
    await storiesView(main, context("view=likeliest"));
    const best = stories.reduce((a, b) => (b.probability > a.probability ? b : a));
    expect(main.querySelector(".item")?.getAttribute("data-id")).toBe(best.id);
    expect(main.querySelector<HTMLAnchorElement>(".pager a")?.getAttribute("href")).toBe("/?view=likeliest&p=2");
  });

  it("explains an API failure instead of showing nothing", async () => {
    vi.spyOn(api, "getStories").mockRejectedValue(new api.ApiError(0, "Could not reach the API."));
    await storiesView(main, context());
    expect(main.querySelector(".error")?.textContent).toBe("Could not reach the API. Is it running?");
  });
});

describe("story page", () => {
  it("shows the story, its stats and the top 12 reasons plus the rest summed", async () => {
    await storyView(main, story.id, context());
    expect(main.querySelector(".story-head h1 a")?.getAttribute("href")).toBe(story.url);
    expect(main.querySelector(".back")?.getAttribute("href")).toBe("/");
    const stats = [...main.querySelectorAll(".stat")].map((stat) =>
      [...stat.children].map((child) => child.textContent),
    );
    expect(stats[0][0]).toBe("Model score");
    expect(stats[0][1]).toBe("0.29");
    expect(stats[0][2]).toMatch(/^\d+(st|nd|rd|th) of 63 in the last 24 hours$/);
    expect(stats[1]).toEqual(["Verdict", "Not likely", "Score is under the viral threshold"]);
    expect(stats[2]).toEqual(["Points", "1", "Still climbing: under 3 days old"]);
    expect(stats[3]).toEqual(["Posted", "29 minutes ago", "Mon 7 Dec 10:10 UTC"]);
    const rows = main.querySelectorAll(".shap tbody tr");
    expect(rows).toHaveLength(13);
    expect(texts(main, ".shap tbody th").slice(0, 2)).toEqual(["Site’s viral rate", "Capital letters in title"]);
    expect(texts(main, ".shap tbody .num").slice(0, 3)).toEqual(["+0.66", "+0.39", "−0.28"]);
    expect(rows[12].textContent).toContain("24 other inputs");
    // The largest contribution spans the full half-track; a negative one grows leftward.
    expect(rows[0].querySelector<HTMLElement>(".shap-bar")?.getAttribute("style")).toBe("left:50%;width:50%");
    expect(rows[2].querySelector<HTMLElement>(".shap-bar")?.getAttribute("style")).toMatch(/^right:50%;width:2\d\./);
    expect(main.querySelector(".explain")?.textContent).toContain(
      "starts at the model’s average, −2.09 in log-odds. Each input below pushes that up or down; together they add +1.19, ending at −0.90, which is a score of 0.29.",
    );
  });

  it("expands to all 36 inputs and back", async () => {
    await storyView(main, story.id, context());
    const toggle = main.querySelector<HTMLButtonElement>(".chart-foot button")!;
    expect(toggle.textContent).toBe("Show all 36 inputs");
    toggle.click();
    expect(main.querySelectorAll(".shap tbody tr")).toHaveLength(36);
    expect(toggle.textContent).toBe("Show top 12");
    toggle.click();
    expect(main.querySelectorAll(".shap tbody tr")).toHaveLength(13);
  });

  it("still renders when the list fails, without the rank", async () => {
    vi.spyOn(api, "getStories").mockRejectedValue(new Error("down"));
    await storyView(main, story.id, context());
    expect(main.querySelector(".stat-note")?.textContent).toBe("Ranks stories; not a chance");
  });

  it("says so when the story is not scored", async () => {
    vi.spyOn(api, "getStory").mockRejectedValue(new api.ApiError(404, "story x is not scored"));
    await storyView(main, "x", context());
    expect(main.querySelector(".error")?.textContent).toMatch(/not scored/);
    expect(main.querySelector(".back")).not.toBeNull();
  });

  it("ranks by score", () => {
    const pool = [
      { id: "a", probability: 0.9 },
      { id: "b", probability: 0.5 },
      { id: "c", probability: 0.5 },
      { id: "d", probability: 0.1 },
    ] as StorySummary[];
    expect(["a", "b", "c", "d", "z"].map((id) => scoreRank(pool, id))).toEqual([1, 2, 2, 4, null]);
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 112].map(ordinal)).toEqual([
      "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "112th",
    ]);
  });
});

describe("ask page", () => {
  it("with no question, offers every suggestion as a link that asks it, and calls nothing", () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    askView(main, context());
    expect(main.querySelector(".answer-card")).toBeNull();
    expect(main.querySelector(".paa h2")?.textContent).toBe("Try asking");
    const links = [...main.querySelectorAll<HTMLAnchorElement>("a.paa-q")];
    expect(links.map((link) => link.textContent)).toEqual([...SUGGESTED_QUESTIONS]);
    expect(links[0].getAttribute("href")).toBe(askHref(SUGGESTED_QUESTIONS[0]));
    expect(new URL(links[0].href, "http://x").searchParams.get("q")).toBe(SUGGESTED_QUESTIONS[0]);
    expect(ask).not.toHaveBeenCalled();
  });

  it("asks the question in the URL and shows the answer and its sources on top", async () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    const question = SUGGESTED_QUESTIONS[0];
    askView(main, context(`q=${encodeURIComponent(question)}`));
    expect(ask).toHaveBeenCalledWith(question);
    expect(main.querySelector<HTMLInputElement>(".searchbox input")?.value).toBe(question);
    expect(main.querySelector(".answer-q")?.textContent).toBe(question);
    expect(main.querySelector(".skeleton")).not.toBeNull();
    await flush();
    expect(main.querySelector(".skeleton")).toBeNull();
    expect(main.querySelectorAll(".answer ul > li")).toHaveLength(5);
    expect(main.querySelector(".sources-head")?.textContent).toBe("From 10 stories, most similar first");
    const sources = main.querySelectorAll(".sources li");
    expect(sources).toHaveLength(5);
    expect(sources[0].querySelector("a")?.getAttribute("href")).toBe("/story/50716345");
    expect(sources[0].querySelector(".subtext")?.textContent).toBe("511 points·Viral");
    main.querySelector<HTMLButtonElement>(".answer-card .button-quiet")!.click();
    expect(main.querySelectorAll(".sources li")).toHaveLength(10);
    // The question being answered leaves the "People also ask" list.
    expect(main.querySelector(".paa h2")?.textContent).toBe("People also ask");
    expect(texts(main, "a.paa-q")).toEqual(SUGGESTED_QUESTIONS.slice(1));
  });

  it("sends a typed question by going to its URL", () => {
    const go = vi.spyOn(router, "navigate").mockImplementation(() => {});
    askView(main, context());
    const input = main.querySelector<HTMLInputElement>(".searchbox input")!;
    input.value = "  Which posts are about Rust?  ";
    main.querySelector("form")!.dispatchEvent(new Event("submit", { cancelable: true }));
    expect(go).toHaveBeenCalledWith("/ask?q=Which+posts+are+about+Rust%3F");
  });

  it("does nothing on an empty question", () => {
    const go = vi.spyOn(router, "navigate").mockImplementation(() => {});
    askView(main, context());
    main.querySelector("form")!.dispatchEvent(new Event("submit", { cancelable: true }));
    expect(go).not.toHaveBeenCalled();
  });

  it("asks each question once, so going back to it costs nothing", async () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    askView(main, context("q=one"));
    await flush();
    askView(main, context("q=two"));
    await flush();
    askView(main, context("q=one"));
    await flush();
    expect(ask.mock.calls).toEqual([["one"], ["two"]]);
    expect(main.querySelectorAll(".sources li")).toHaveLength(5);
  });

  it("shows a failed answer with a retry that asks again", async () => {
    const ask = vi
      .spyOn(api, "askQuestion")
      .mockRejectedValueOnce(new api.ApiError(502, "OpenRouter returned no answer"))
      .mockResolvedValueOnce(answer);
    askView(main, context("q=themes"));
    await flush();
    expect(main.querySelector(".answer-card .error")?.textContent).toBe(
      "The answering service failed. Try again in a moment.",
    );
    main.querySelector<HTMLButtonElement>(".answer-card .button")!.click();
    await flush();
    expect(main.querySelectorAll(".answer li")).toHaveLength(5);
    expect(ask).toHaveBeenCalledTimes(2);
  });

  it("refuses an over-long question from the URL without calling the API", async () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    askView(main, context(`q=${"a".repeat(api.MAX_QUESTION_LENGTH + 1)}`));
    await flush();
    expect(main.querySelector(".answer-card .error")?.textContent).toBe("Questions must be 1 to 500 characters.");
    expect(main.querySelector(".answer-card button")).toBeNull();
    expect(ask).not.toHaveBeenCalled();
  });

  it("ignores an answer that arrives after the reader left", async () => {
    let resolve!: (value: AskResponse) => void;
    vi.spyOn(api, "askQuestion").mockReturnValue(new Promise((r) => (resolve = r)));
    const controller = new AbortController();
    askView(main, context("q=late", controller.signal));
    controller.abort();
    resolve(answer);
    await flush();
    expect(main.querySelector(".answer")).toBeNull();
  });
});
