import { ApiError, MAX_QUESTION_LENGTH, askQuestion, describeError } from "../api";
import { eyebrow, hnThreadLink, icon, message, siteOf, statusBadge, storyHref } from "../components";
import { h } from "../dom";
import { dateOnly, plural } from "../format";
import { renderMarkdown } from "../markdown";
import { navigate } from "../router";
import { statusOf } from "../status";
import type { AskResponse } from "../types";
import type { ViewContext } from "./context";

/** The same suggestions as the Streamlit frontend. */
export const SUGGESTED_QUESTIONS: readonly string[] = [
  "For the viral posts, what are their common topics?",
  "What are people saying about AI coding agents?",
  "Which posts are about security?",
  "What kinds of Show HN projects are among the viral posts?",
  "Which posts are about programming languages?",
];
const SOURCES_SHOWN = 5;

interface Answered {
  response: AskResponse;
  seconds: number;
}

// Kept for the whole visit: going back to an earlier question, or returning from a
// source story, shows its answer again. Each /ask call costs credit, so a question is
// sent at most once unless it failed.
const answers = new Map<string, Promise<Answered>>();

/** Test hook: forget cached answers. */
export function resetAskState(): void {
  answers.clear();
}

export function askHref(question: string): string {
  return `/ask?${new URLSearchParams({ q: question })}`;
}

function answerFor(question: string): Promise<Answered> {
  let answer = answers.get(question);
  if (!answer) {
    const started = performance.now();
    answer =
      question.length > MAX_QUESTION_LENGTH
        ? Promise.reject(new ApiError(422, "too long"))
        : askQuestion(question).then((response) => ({ response, seconds: (performance.now() - started) / 1000 }));
    answers.set(question, answer);
    answer.catch(() => answers.delete(question)); // a failure can be retried
  }
  return answer;
}

/** The question in the URL, trimmed; empty when there is none. */
export function currentQuestion(query: URLSearchParams): string {
  return (query.get("q") ?? "").trim();
}

export function askView(main: HTMLElement, { query, signal, setTitle }: ViewContext): void {
  const question = currentQuestion(query);
  if (question) setTitle(question);

  const input = h("input", {
    type: "search",
    name: "q",
    value: question,
    maxlength: MAX_QUESTION_LENGTH,
    placeholder: "Ask anything about Hacker News stories…",
    "aria-label": "Ask your own question",
    autocomplete: "off",
    enterkeyhint: "search",
  });
  const form = h(
    "form",
    {
      class: "askbox",
      role: "search",
      onsubmit: (event: Event) => {
        event.preventDefault();
        const asked = input.value.trim();
        if (!asked) {
          input.focus();
          return;
        }
        navigate(askHref(asked));
      },
    },
    icon("search", 18),
    input,
    h("button", { type: "submit", class: "button button-primary" }, "Ask"),
  );

  const others = SUGGESTED_QUESTIONS.filter((suggestion) => suggestion !== question);
  main.replaceChildren(
    h(
      "section",
      { class: "ask" },
      h(
        "header",
        { class: "hero" },
        eyebrow("Ask HN"),
        h("h1", {}, "Ask about the viral Hacker News posts"),
        h(
          "p",
          { class: "lede" },
          "Each question is answered independently, using the stories over 100 points from the last 14 days that are most similar to it. Off-topic requests receive a fixed reply.",
        ),
      ),
      h(
        "aside",
        { class: "note" },
        icon("info", 18),
        h(
          "p",
          {},
          h("strong", {}, "A quick note: "),
          "Each question is answered independently, without memory of previous questions or answers. Make sure to include all the context you need in each question!",
        ),
      ),
      form,
      question ? answerCard(question, signal) : null,
      h(
        "section",
        { class: "paa card", "aria-labelledby": "paa-title" },
        h("h2", { id: "paa-title" }, question ? "People also ask" : "Try a question"),
        h(
          "ul",
          { class: "paa-list" },
          ...others.map((suggestion) =>
            h(
              "li",
              {},
              h(
                "a",
                { class: "paa-q", href: askHref(suggestion) },
                h("span", {}, suggestion),
                h("span", { class: "chevron" }, icon("chevron")),
              ),
            ),
          ),
        ),
      ),
    ),
  );
  if (!question) input.focus();
}

function answerCard(question: string, signal: AbortSignal): HTMLElement {
  const body = h("div", { class: "answer-body", "aria-live": "polite", "aria-busy": "true" });
  const card = h(
    "article",
    { class: "card answer-card" },
    h("p", { class: "answer-q" }, h("span", { class: "answer-q-label" }, "Q:"), " ", question),
    body,
  );
  fill(body, question, signal);
  return card;
}

function fill(body: HTMLElement, question: string, signal: AbortSignal): void {
  body.setAttribute("aria-busy", "true");
  body.replaceChildren(
    h("p", { class: "thinking" }, "Asking Hacker News…"),
    h("div", { class: "skeleton", "aria-hidden": "true" }, h("span", {}), h("span", {}), h("span", {})),
  );
  answerFor(question).then(
    (answered) => {
      if (signal.aborted) return;
      body.setAttribute("aria-busy", "false");
      body.replaceChildren(...answerNodes(answered));
    },
    (error: unknown) => {
      if (signal.aborted) return;
      body.setAttribute("aria-busy", "false");
      const retry =
        error instanceof ApiError && error.status === 422
          ? null
          : h("button", { type: "button", class: "button", onclick: () => fill(body, question, signal) }, "Try again");
      body.replaceChildren(message(describeError(error), "error"), ...(retry ? [retry] : []));
    },
  );
}

const POSTED = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });

/** "07 Dec 10:10 UTC", as in the Streamlit sources table. */
export function postedLabel(seconds: number): string {
  return `${POSTED.format(new Date(seconds * 1000)).replace(",", "")} UTC`;
}

function answerNodes({ response, seconds }: Answered): Node[] {
  const { answer, sources, recorded_at } = response;
  const label = recorded_at ? `Recorded on ${dateOnly(new Date(recorded_at))}` : `Answered in ${seconds.toFixed(1)} seconds`;
  const nodes: Node[] = [
    h("h2", { class: "answer-head" }, "Answer"),
    h("div", { class: "answer" }, renderMarkdown(answer)),
    h("p", { class: "caption" }, `${label} from ${plural(sources.length, "story", "stories")}.`),
  ];
  if (sources.length === 0) return nodes;

  const tbody = h("tbody", {});
  const show = (count: number) =>
    tbody.replaceChildren(
      ...sources.slice(0, count).map((story) =>
        h(
          "tr",
          {},
          h("td", { class: "cell-story" }, h("a", { href: storyHref(story.id) }, story.title ?? "(Untitled)"), h("span", { class: "cell-site" }, siteOf(story))),
          h("td", { class: "num" }, story.points.toLocaleString("en-US")),
          h("td", { class: "cell-posted" }, postedLabel(story.created_at_i)),
          h("td", {}, statusBadge(statusOf(story))),
          h("td", {}, hnThreadLink(story.id)),
        ),
      ),
    );
  show(SOURCES_SHOWN);
  nodes.push(
    h("h3", { class: "sources-head" }, "Stories it drew from, most similar first"),
    h(
      "div",
      { class: "table-wrap" },
      h(
        "table",
        { class: "sources" },
        h(
          "thead",
          {},
          h(
            "tr",
            {},
            h("th", { scope: "col" }, "Title"),
            h("th", { scope: "col", class: "num" }, "Points"),
            h("th", { scope: "col" }, "Posted"),
            h("th", { scope: "col" }, "Status"),
            h("th", { scope: "col" }, "Discussion"),
          ),
        ),
        tbody,
      ),
    ),
  );
  if (sources.length > SOURCES_SHOWN) {
    nodes.push(
      h(
        "button",
        {
          type: "button",
          class: "button button-quiet",
          onclick: (event: Event) => {
            show(sources.length);
            (event.currentTarget as HTMLElement).remove();
          },
        },
        `Show all ${sources.length}`,
      ),
    );
  }
  return nodes;
}
