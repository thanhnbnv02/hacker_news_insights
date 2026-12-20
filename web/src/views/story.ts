import { describeError, getStories, getStory } from "../api";
import { EXTERNAL, dataDate, eyebrow, hnThreadLink, icon, loading, message, siteOf, statusBadge } from "../components";
import { h } from "../dom";
import { signed, staleSince, timeAgo, utcStamp } from "../format";
import { finalLogOdds, sortedContributions, topContributions } from "../shap";
import { shapChart } from "../shapChart";
import { STATUS_LABEL, statusOf, verdictNote } from "../status";
import type { StoryDetail, StorySummary } from "../types";
import type { ViewContext } from "./context";
import { listUrl } from "./predict";

export const TOP_FACTORS = 10;

/** "1st", "2nd", "3rd", "11th", "112th". */
export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${suffix}`;
}

/** 1-based rank of `id` by model score among `stories`, or null if it is not there. */
export function scoreRank(stories: StorySummary[], id: string): number | null {
  const story = stories.find((candidate) => candidate.id === id);
  if (!story) return null;
  return stories.filter((other) => other.probability > story.probability).length + 1;
}

export async function storyView(main: HTMLElement, id: string, { signal, now, setTitle }: ViewContext): Promise<void> {
  main.replaceChildren(backLink(), loading("Loading story analysis…", signal));
  // The list only adds the "Nth of M" line, so the page does not fail without it.
  const listing = getStories().catch(() => null);
  let story: StoryDetail;
  try {
    story = await getStory(id);
  } catch (error) {
    if (!signal.aborted) {
      main.replaceChildren(backLink(), message("We couldn’t load this story’s analysis.", "error", describeError(error)));
    }
    return;
  }
  const stories = await listing;
  if (signal.aborted) return;
  setTitle(story.title ?? "Story analysis");

  const newest = staleSince(stories ?? [], now);
  const shownNow = newest === null ? now : newest * 1000;
  const status = statusOf(story);
  const rank = stories ? scoreRank(stories, story.id) : null;
  const shap = story.prediction.shap;
  const base = story.prediction.base_value;
  const final = finalLogOdds(story.prediction);

  main.replaceChildren(
    backLink(),
    h(
      "article",
      { class: "analysis" },
      h(
        "header",
        { class: "hero hero-tight" },
        eyebrow("Story analysis"),
        h("h1", {}, story.title ?? "(Untitled story)"),
        h("p", { class: "site" }, siteOf(story)),
        h(
          "p",
          { class: "story-links" },
          story.url ? h("a", { href: story.url, ...EXTERNAL, class: "external" }, "Read original article", icon("external")) : null,
          hnThreadLink(story.id, "View discussion on Hacker News"),
        ),
        dataDate(newest),
      ),
      h(
        "div",
        { class: "verdict-row" },
        h(
          "section",
          { class: "panel panel-score", "aria-label": "Virality score" },
          h("p", { class: "panel-label" }, "Virality score"),
          h("p", { class: "panel-value" }, story.probability.toFixed(2), h("span", { class: "panel-unit" }, " / 1.00")),
          rank !== null && stories
            ? h("p", { class: "panel-note" }, `${ordinal(rank)} highest of ${stories.length.toLocaleString("en-US")} stories in the last 24h.`)
            : null,
        ),
        h(
          "section",
          { class: `panel panel-verdict panel-${status}`, "aria-label": "Virality verdict" },
          h("p", { class: "panel-label" }, "Virality verdict"),
          h("p", { class: "panel-value" }, STATUS_LABEL[status]),
          h("p", { class: "panel-note" }, verdictNote(status)),
        ),
      ),
      h(
        "section",
        { class: "card why", "aria-labelledby": "why-title" },
        h("h2", { id: "why-title" }, "Why this prediction?"),
        legend(),
        shapChart(topContributions(shap, TOP_FACTORS)),
        h(
          "p",
          { class: "caption" },
          "These are the model’s strongest contributing factors. They explain the prediction, but do not prove what caused a story’s performance.",
        ),
      ),
      h(
        "section",
        { class: "card points", "aria-labelledby": "points-title" },
        h("h2", { id: "points-title", class: "panel-label" }, "Points at time of collection"),
        h("p", { class: "points-value" }, story.points.toLocaleString("en-US"), " ", statusBadge(status)),
        h(
          "p",
          { class: "caption" },
          "The number of points recorded when this story was collected for our dataset. Its score on Hacker News may have changed since then. ",
          `Posted ${timeAgo(story.created_at_i, shownNow)} (${utcStamp(story.created_at_i)}).`,
        ),
      ),
      h(
        "details",
        { class: "card behind" },
        h("summary", {}, "Behind the prediction"),
        h("h3", {}, "Full feature analysis"),
        h("p", {}, "Explore how every feature contributed to the model’s output."),
        shapChart(sortedContributions(shap)),
        h("h3", {}, "How the model calculates its output"),
        h(
          "div",
          { class: "metrics" },
          metric("Baseline output", signed(base, 3)),
          metric("Final output", signed(final, 3)),
          metric("Virality score", story.probability.toFixed(2)),
        ),
        h(
          "p",
          { class: "caption" },
          "Feature contributions are added to the baseline to produce the final model output. These values are expressed in log-odds. ",
          "The virality score is the final output passed through a logistic function, so it always falls between 0 and 1.",
        ),
      ),
    ),
  );
}

function backLink(): HTMLElement {
  return h("a", { href: listUrl(), class: "back" }, icon("arrow-left"), "Back to stories");
}

function legend(): HTMLElement {
  return h(
    "p",
    { class: "legend" },
    h("span", { class: "swatch pos", "aria-hidden": "true" }),
    "Higher score",
    h("span", { class: "swatch neg", "aria-hidden": "true" }),
    "Lower score",
    h("span", { class: "swatch other", "aria-hidden": "true" }),
    "Other features combined",
  );
}

function metric(label: string, value: string): HTMLElement {
  return h("div", { class: "metric" }, h("span", { class: "metric-label" }, label), h("span", { class: "metric-value" }, value));
}
