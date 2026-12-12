import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import askFixture from "./__fixtures__/ask.json";
import storiesFixture from "./__fixtures__/stories.json";
import storyFixture from "./__fixtures__/story.json";
import * as api from "./api";
import { scoreBar } from "./components";
import * as router from "./router";
import css from "./style.css?raw";
import { STATUS_LABEL, statusOf, verdictNote } from "./status";
import type { AskResponse, StoryDetail, StorySummary } from "./types";
import { SUGGESTED_QUESTIONS, askHref, askView, postedLabel, resetAskState } from "./views/ask";
import type { ViewContext } from "./views/context";
import { howView } from "./views/how";
import { DEFAULT_STATE, PAGE_SIZE, filterAndSort, predictView, readState, writeState } from "./views/predict";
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

/** A story with only the fields a test cares about. */
function make(id: string, fields: Partial<StorySummary>): StorySummary {
  return {
    id, title: `Story ${id}`, url: null, points: 1, created_at_i: 1_796_600_000,
    probability: 0.1, viral: false, viral_source: "model", ...fields,
  };
}

let main: HTMLElement;
beforeEach(() => {
  main = document.createElement("main");
  document.body.replaceChildren(main);
  history.replaceState(null, "", "/");
  vi.spyOn(api, "getStories").mockResolvedValue(stories);
  vi.spyOn(api, "getStory").mockResolvedValue(story);
});
afterEach(() => {
  vi.restoreAllMocks();
  resetAskState();
});

describe("status labels", () => {
  it("follow the API's viral and viral_source, as the Streamlit frontend does", () => {
    expect(statusOf({ viral: true, viral_source: "points" })).toBe("already");
    expect(statusOf({ viral: false, viral_source: "points" })).toBe("not-viral");
    expect(statusOf({ viral: true, viral_source: "model" })).toBe("likely");
    expect(statusOf({ viral: false, viral_source: "model" })).toBe("not-likely");
    expect(Object.values(STATUS_LABEL)).toEqual(["Already viral", "Likely viral", "Not likely viral", "Not viral"]);
    expect(verdictNote("already")).toBe("Based on observed points (more than 100 points), not the model score.");
  });
});

describe("predict: list state", () => {
  it("reads and writes the URL, keeping a plain visit at /", () => {
    expect(readState(new URLSearchParams())).toEqual(DEFAULT_STATE);
    expect(writeState(DEFAULT_STATE)).toBe("/");
    const state = { ...DEFAULT_STATE, search: "rust", status: "likely" as const, min: 0.3, max: 0.5, sort: "points" as const, dir: "desc" as const, page: 2 };
    const url = writeState(state);
    expect(url).toBe("/?q=rust&status=likely&min=0.30&max=0.50&sort=points&dir=desc&page=2");
    expect(readState(new URL(url, "http://x").searchParams)).toEqual(state);
  });

  it("repairs bad URL values", () => {
    const state = readState(new URLSearchParams("status=bogus&min=0.9&max=0.2&sort=nope&page=-3"));
    expect(state).toMatchObject({ status: "all", min: 0.2, max: 0.9, sort: "probability", dir: "desc", page: 1 });
    expect(readState(new URLSearchParams("sort=title")).dir).toBe("asc");
  });

  it("filters by title, status and score range, and sorts with a stable tie-break", () => {
    const pool = [
      make("a", { title: "Rust in 2026", probability: 0.9, viral: true }),
      make("b", { title: "Go tips", probability: 0.4, points: 150, viral: true, viral_source: "points" }),
      make("c", { title: "rusty bikes", probability: 0.4 }),
      make("d", { title: null, probability: 0.05, viral_source: "points" }),
    ];
    const ids = (change: Partial<typeof DEFAULT_STATE>) => filterAndSort(pool, { ...DEFAULT_STATE, ...change }).map((s) => s.id);
    expect(ids({})).toEqual(["a", "b", "c", "d"]);
    expect(ids({ search: "RUST" })).toEqual(["a", "c"]);
    expect(ids({ status: "already" })).toEqual(["b"]);
    expect(ids({ status: "not-viral" })).toEqual(["d"]);
    expect(ids({ min: 0.3, max: 0.5 })).toEqual(["b", "c"]);
    expect(ids({ sort: "points", dir: "desc" })).toEqual(["b", "a", "c", "d"]);
    expect(ids({ sort: "title", dir: "asc" })).toEqual(["d", "b", "a", "c"]); // "rust in" < "rusty"
    expect(ids({ sort: "status", dir: "asc" })).toEqual(["b", "a", "c", "d"]);
  });
});

describe("predict page", () => {
  it("shows the headline, summary cards and the highest scores first, 25 a page", async () => {
    await predictView(main, context());
    expect(main.querySelector(".eyebrow")?.textContent).toBe("HN Insights");
    expect(main.querySelector("h1")?.textContent).toBe("Can this Hacker News story go viral?");
    // The list is 24 h, so the settled rule (3+ days) is left to the story page.
    expect(main.querySelector(".lede")?.textContent).toBe(
      "Assess a story’s viral potential: stories over 100 points are already viral; the model classifies the rest.",
    );
    const cards = [...main.querySelectorAll(".summary-card")].map((card) =>
      [...card.children].map((child) => child.textContent),
    );
    expect(cards).toEqual([
      ["Stories (last 24h)", "63", "Click any title to inspect its score"],
      ["Already viral", "0", "Already crossed 100 points on HN"],
      ["Likely viral", "24", "Not yet over 100 points, flagged by the model"],
      ["Not likely viral", "39", "Not yet over 100 points, below the model cutoff"],
    ]);
    const rows = main.querySelectorAll(".stories tbody tr");
    expect(rows).toHaveLength(PAGE_SIZE);
    expect(rows[0].getAttribute("data-id")).toBe("50792713");
    expect(rows[0].querySelector(".row-link")?.getAttribute("href")).toBe("/story/50792713");
    expect(rows[0].querySelector(".scorebar-num")?.textContent).toBe("0.71");
    expect(rows[0].querySelector(".badge")?.textContent).toBe("Likely viral");
    expect(texts(main, ".stories th")).toEqual(["Story↕", "Points↕", "Model score↓", "Status↕", "Posted↕"]);
    expect(main.querySelector(".table-foot .caption")?.textContent).toBe(
      "Showing 1–25 of 63 matching stories (63 total in the last 24h).",
    );
    expect(main.querySelector(".pager-text")?.textContent).toBe("Page 1 of 3");
  });

  it("filters as you type and remembers it in the URL", async () => {
    await predictView(main, context());
    const search = main.querySelector<HTMLInputElement>(".filters input[type=search]")!;
    search.value = "ai";
    search.dispatchEvent(new Event("input"));
    expect(main.querySelectorAll(".stories tbody tr")).toHaveLength(12);
    expect(location.pathname + location.search).toBe("/?q=ai");
    expect(main.querySelector(".table-foot .caption")?.textContent).toBe(
      "Showing 1–12 of 12 matching stories (63 total in the last 24h).",
    );
  });

  it("filters by status from a summary card, and back to all with a second click", async () => {
    await predictView(main, context());
    const likely = () => main.querySelector<HTMLButtonElement>(".summary-likely")!;
    likely().click();
    expect(main.querySelectorAll(".stories tbody tr")).toHaveLength(24);
    expect(likely().getAttribute("aria-pressed")).toBe("true");
    expect(main.querySelector<HTMLSelectElement>(".filters select")?.value).toBe("likely");
    likely().click();
    expect(main.querySelector(".pager-text")?.textContent).toBe("Page 1 of 3");
  });

  it("keeps the score range in order and filters by it", async () => {
    await predictView(main, context());
    const [min, max] = main.querySelectorAll<HTMLInputElement>(".range-pair input");
    min.value = "0.3";
    min.dispatchEvent(new Event("input"));
    max.value = "0.5";
    max.dispatchEvent(new Event("input"));
    expect(main.querySelector(".range-text")?.textContent).toBe("0.30 – 0.50");
    expect(main.querySelectorAll(".stories tbody tr")).toHaveLength(8);
    max.value = "0.2"; // dragged below the minimum: the minimum follows
    max.dispatchEvent(new Event("input"));
    expect(min.value).toBe("0.2");
  });

  it("sorts by a column and pages through", async () => {
    await predictView(main, context());
    const header = (label: string) =>
      [...main.querySelectorAll<HTMLButtonElement>(".stories th button")].find((b) => b.textContent?.startsWith(label))!;
    header("Points").click();
    expect(main.querySelector(".stories tbody tr")?.getAttribute("data-id")).toBe("50787125");
    expect(location.search).toBe("?sort=points&dir=desc");
    header("Points").click();
    expect(location.search).toBe("?sort=points&dir=asc");
    [...main.querySelectorAll<HTMLButtonElement>(".pager button")][1].click();
    expect(main.querySelector(".pager-text")?.textContent).toBe("Page 2 of 3");
    expect(location.search).toBe("?sort=points&dir=asc&page=2");
  });

  it("restores filters from the URL, clamping a page past the end", async () => {
    await predictView(main, context("status=likely&page=2"));
    expect(main.querySelector(".table-foot .caption")?.textContent).toBe(
      "Showing 1–24 of 24 matching stories (63 total in the last 24h).",
    );
  });

  it("says when nothing matches, and when the service is down", async () => {
    await predictView(main, context("q=zzzz-no-such-title"));
    expect(main.querySelector(".results .notice")?.textContent).toBe("No stories match your search and filters.");
    vi.spyOn(api, "getStories").mockRejectedValue(new api.ApiError(0, "Could not reach the API."));
    await predictView(main, context());
    expect(main.querySelector(".notice-error")?.textContent).toBe(
      "We couldn’t connect to the prediction service.Could not reach the API. Is it running?",
    );
  });
});

describe("story analysis", () => {
  it("shows the score, the verdict and the top 10 factors plus the rest combined", async () => {
    await storyView(main, story.id, context());
    expect(main.querySelector(".eyebrow")?.textContent).toBe("Story analysis");
    expect(main.querySelector("h1")?.textContent).toBe(story.title);
    expect(main.querySelector(".site")?.textContent).toBe("probelab.io");
    expect(texts(main, ".story-links a")).toEqual(["Read original article", "View discussion on Hacker News"]);
    expect(main.querySelector(".panel-score .panel-value")?.textContent).toBe("0.29 / 1.00");
    expect(main.querySelector(".panel-score .panel-note")?.textContent).toBe(
      "30th highest of 63 stories in the last 24h.",
    );
    expect(main.querySelector(".panel-verdict .panel-value")?.textContent).toBe("Not likely viral");
    expect(main.querySelector(".panel-verdict .panel-note")?.textContent).toBe(
      "Fresh story (at or under 100 points): classified using the model’s validation threshold.",
    );
    const why = main.querySelector(".why")!;
    expect(why.querySelector("h2")?.textContent).toBe("Why this prediction?");
    const rows = why.querySelectorAll(".shap tbody tr");
    expect(rows).toHaveLength(11);
    expect(texts(why, ".shap tbody th").slice(0, 3)).toEqual(["Website’s historical viral rate", "Capital letters in headline", "Headline length"]);
    expect(rows[10].textContent).toContain("26 other features combined");
    expect(texts(why, ".shap tbody .num").slice(0, 3)).toEqual(["+0.66", "+0.39", "−0.28"]);
    expect(rows[0].querySelector(".shap-bar")?.getAttribute("style")).toBe("left:50%;width:50%");
    expect(main.querySelector(".points-value")?.textContent).toBe("1 Not likely viral");
  });

  it("explains the calculation behind the prediction", async () => {
    await storyView(main, story.id, context());
    const behind = main.querySelector("details.behind")!;
    expect(behind.querySelector("summary")?.textContent).toBe("Behind the prediction");
    expect(behind.querySelectorAll(".shap tbody tr")).toHaveLength(36);
    expect(texts(behind, ".metric")).toEqual(["Baseline output−2.087", "Final output−0.902", "Virality score0.29"]);
  });

  it("goes back to the list with its filters", async () => {
    await predictView(main, context("status=likely&sort=points&dir=desc"));
    await storyView(main, story.id, context());
    expect(main.querySelector(".back")?.getAttribute("href")).toBe("/?status=likely&sort=points&dir=desc");
  });

  it("still renders when the list fails, without the rank", async () => {
    vi.spyOn(api, "getStories").mockRejectedValue(new Error("down"));
    await storyView(main, story.id, context());
    expect(main.querySelector(".panel-score .panel-value")?.textContent).toBe("0.29 / 1.00");
    expect(main.querySelector(".panel-score .panel-note")).toBeNull();
  });

  it("says so when the story can't be loaded", async () => {
    vi.spyOn(api, "getStory").mockRejectedValue(new api.ApiError(404, "story x is not scored"));
    await storyView(main, "x", context());
    expect(main.querySelector(".notice-error p")?.textContent).toBe("We couldn’t load this story’s analysis.");
    expect(main.querySelector(".back")).not.toBeNull();
  });

  it("ranks by score", () => {
    const pool = [make("a", { probability: 0.9 }), make("b", { probability: 0.5 }), make("c", { probability: 0.5 }), make("d", { probability: 0.1 })];
    expect(["a", "b", "c", "d", "z"].map((id) => scoreRank(pool, id))).toEqual([1, 2, 2, 4, null]);
    expect([1, 2, 3, 4, 11, 12, 13, 21, 22, 112].map(ordinal)).toEqual([
      "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "112th",
    ]);
  });
});

describe("how it works", () => {
  it("has the Streamlit frontend's three cards", () => {
    howView(main, context());
    expect(main.querySelector("h1")?.textContent).toBe("How it works");
    expect(main.querySelector(".lede")?.textContent).toBe(
      "Viral = more than 100 points on Hacker News. Our model scores new stories before the votes roll in.",
    );
    expect(texts(main, ".how-card h2")).toEqual(["The score (0.00 – 1.00)", "Status labels", "Explore & Ask HN"]);
    expect(texts(main, ".how-score p")).toEqual(["Ranks viral signals from the headline, site, timing & author."]);
    expect(texts(main, ".status-list dt")).toEqual(["Already viral", "Likely viral", "Not likely viral"]);
    expect(texts(main, ".status-list dd")).toEqual(["Over 100 points on HN", "Predicted to take off", "Predicted to stay ≤ 100"]);
    expect(texts(main, ".how-steps li")).toEqual([
      "Click any story in Predict to see what pushed its score up or down.",
      "Ask HN chats with stories over 100 points from the last 14 days.",
    ]);
  });
});

describe("score wording, as in the Streamlit frontend", () => {
  const PROBABILITY_WORDING = /% chance|not a probability|not percentages/i;

  it("never says what the score is not", async () => {
    await predictView(main, context());
    expect(main.textContent).not.toMatch(PROBABILITY_WORDING);
    expect(main.innerHTML).not.toMatch(PROBABILITY_WORDING);
    await storyView(main, story.id, context());
    expect(main.textContent).toContain("These values are expressed in log-odds. The virality score");
    expect(main.innerHTML).not.toMatch(PROBABILITY_WORDING);
    howView(main, context());
    expect(main.innerHTML).not.toMatch(PROBABILITY_WORDING);
  });

  it("titles the score bar with the score alone", () => {
    expect(scoreBar(0.62, "likely").title).toBe("Model score 0.62 out of 1.00.");
  });
});

describe("status colours, from the Streamlit frontend's STATUS_PALETTE", () => {
  const token = (name: string) => css.match(new RegExp(`--${name}:\\s*([^;]+);`))?.[1].trim();

  it("draws Already viral blue, Likely viral green and Not likely viral red", () => {
    expect(token("already")).toBe("#2f6ca8");
    expect([token("likely-bar"), token("likely-ink"), token("likely-bg"), token("likely-line")]).toEqual([
      "#2e7d5b", "#22604a", "rgba(46, 125, 91, 0.14)", "rgba(46, 125, 91, 0.45)",
    ]);
    expect([token("notlikely-bar"), token("notlikely-ink"), token("notlikely-bg"), token("notlikely-line")]).toEqual([
      "#c24a3e", "#9e3328", "rgba(194, 74, 62, 0.12)", "rgba(194, 74, 62, 0.4)",
    ]);
  });

  it("draws SHAP bars and the score scale from the same green and red", () => {
    expect(token("toward")).toBe("var(--likely-bar)");
    expect(token("away")).toBe("var(--notlikely-bar)");
    expect(css).toContain(".scale-fill { display: block; height: 100%; width: 100%; background: linear-gradient(90deg, var(--notlikely-bar), var(--likely-bar)); }");
  });

  it("colours every Likely viral mark green, not the orange brand accent", () => {
    for (const selector of [".scorebar-likely .scorebar-track > span", ".summary-likely", ".panel-verdict.panel-likely"]) {
      const rule = css.match(new RegExp(`${selector.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")} \\{([^}]*)\\}`))?.[1];
      expect(rule, selector).toContain("var(--likely-bar)");
    }
  });
});

describe("ask HN", () => {
  it("with no question, offers the Streamlit suggestions as links that ask them, and calls nothing", () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    askView(main, context());
    expect(main.querySelector("h1")?.textContent).toBe("Ask about the viral Hacker News posts");
    expect(main.querySelector(".note")?.textContent).toBe(
      "A quick note: Each question is answered independently, without memory of previous questions or answers. Make sure to include all the context you need in each question!",
    );
    expect(main.querySelector(".answer-card")).toBeNull();
    expect(main.querySelector(".paa h2")?.textContent).toBe("Try a question");
    const links = [...main.querySelectorAll<HTMLAnchorElement>("a.paa-q")];
    expect(links.map((link) => link.textContent)).toEqual([...SUGGESTED_QUESTIONS]);
    expect(new URL(links[0].href, "http://x").searchParams.get("q")).toBe(SUGGESTED_QUESTIONS[0]);
    expect(ask).not.toHaveBeenCalled();
  });

  it("asks the question in the URL and shows the answer, timing and sources", async () => {
    const ask = vi.spyOn(api, "askQuestion").mockResolvedValue(answer);
    const question = SUGGESTED_QUESTIONS[0];
    askView(main, context(`q=${encodeURIComponent(question)}`));
    expect(ask).toHaveBeenCalledWith(question);
    expect(main.querySelector<HTMLInputElement>(".askbox input")?.value).toBe(question);
    expect(main.querySelector(".answer-q")?.textContent).toBe(`Q: ${question}`);
    expect(main.querySelector(".thinking")?.textContent).toBe("Asking Hacker News…");
    await flush();
    expect(main.querySelector(".answer-head")?.textContent).toBe("Answer");
    expect(main.querySelectorAll(".answer ul > li")).toHaveLength(5);
    expect(main.querySelector(".answer-card .caption")?.textContent).toMatch(/^Answered in \d+\.\d seconds from 10 stories\.$/);
    expect(main.querySelector(".sources-head")?.textContent).toBe("Stories it drew from, most similar first");
    expect(texts(main, ".sources th")).toEqual(["Title", "Points", "Posted", "Status", "Discussion"]);
    const rows = main.querySelectorAll(".sources tbody tr");
    expect(rows).toHaveLength(5);
    expect(rows[0].querySelector("a")?.getAttribute("href")).toBe("/story/50716345");
    expect(texts(rows[0], "td").slice(1, 4)).toEqual(["511", postedLabel(1796139710), "Already viral"]);
    main.querySelector<HTMLButtonElement>(".answer-card .button-quiet")!.click();
    expect(main.querySelectorAll(".sources tbody tr")).toHaveLength(10);
    expect(main.querySelector(".paa h2")?.textContent).toBe("People also ask");
    expect(texts(main, "a.paa-q")).toEqual(SUGGESTED_QUESTIONS.slice(1));
  });

  it("formats posted times like the Streamlit table", () => {
    expect(postedLabel(1_796_139_710)).toBe("01 Dec 15:41 UTC");
  });

  it("sends a typed question by going to its URL", () => {
    const go = vi.spyOn(router, "navigate").mockImplementation(() => {});
    askView(main, context());
    const input = main.querySelector<HTMLInputElement>(".askbox input")!;
    input.value = "  Which posts are about Rust?  ";
    main.querySelector("form")!.dispatchEvent(new Event("submit", { cancelable: true }));
    expect(go).toHaveBeenCalledWith(askHref("Which posts are about Rust?"));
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
    expect(main.querySelectorAll(".sources tbody tr")).toHaveLength(5);
  });

  it("shows a failed answer with a retry that asks again", async () => {
    const ask = vi
      .spyOn(api, "askQuestion")
      .mockRejectedValueOnce(new api.ApiError(502, "OpenRouter returned no answer"))
      .mockResolvedValueOnce(answer);
    askView(main, context("q=themes"));
    await flush();
    expect(main.querySelector(".answer-card .notice-error")?.textContent).toBe(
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
    expect(main.querySelector(".answer-card .notice-error")?.textContent).toBe("Questions must be 1 to 500 characters.");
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
