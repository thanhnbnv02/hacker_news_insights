import { ApiError, MAX_QUESTION_LENGTH, askQuestion, describeError } from "../api";
import { icon, message, metaLine, storyHref, titleLine, viralTag } from "../components";
import { h } from "../dom";
import { plural } from "../format";
import { renderMarkdown } from "../markdown";
import { navigate } from "../router";
import type { AskResponse } from "../types";
import type { ViewContext } from "./context";

export const SUGGESTED_QUESTIONS: readonly string[] = [
  "What are the main themes in this fortnight’s viral posts?",
  "Which viral posts are about AI or coding agents?",
  "Were there any big security incidents or vulnerabilities?",
  "Which Show HN projects went viral?",
  "What are people saying about the big tech companies?",
  "Which posts are about programming languages?",
];
const SOURCES_SHOWN = 5;

// Kept for the whole visit: going back to an earlier question, or returning from a
// source story, shows its answer again. Each /ask call costs credit, so a question is
// sent at most once unless it failed.
const answers = new Map<string, Promise<AskResponse>>();

/** Test hook: forget cached answers. */
export function resetAskState(): void {
  answers.clear();
}

export function askHref(question: string): string {
  return `/ask?${new URLSearchParams({ q: question })}`;
}

function answerFor(question: string): Promise<AskResponse> {
  let answer = answers.get(question);
  if (!answer) {
    answer = question.length > MAX_QUESTION_LENGTH ? Promise.reject(new ApiError(422, "too long")) : askQuestion(question);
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
    placeholder: "Ask about recent viral stories",
    "aria-label": "Your question",
    autocomplete: "off",
    enterkeyhint: "search",
  });
  const form = h(
    "form",
    {
      class: "searchbox",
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
    icon("search"),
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
        { class: "page-head" },
        h("h1", {}, "Ask about the viral stories"),
        h(
          "p",
          { class: "lede" },
          "Answers come only from the viral stories of the last 14 days, matched to your question by meaning. ",
          "Each answer lists the stories it drew on.",
        ),
      ),
      form,
      question ? answerCard(question, signal) : null,
      h(
        "section",
        { class: "paa card", "aria-labelledby": "paa-title" },
        h("h2", { id: "paa-title" }, question ? "People also ask" : "Try asking"),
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
  const card = h("article", { class: "card answer-card" }, h("h2", { class: "answer-q" }, question), body);
  fill(body, question, signal);
  return card;
}

function fill(body: HTMLElement, question: string, signal: AbortSignal): void {
  body.setAttribute("aria-busy", "true");
  body.replaceChildren(
    h("p", { class: "thinking" }, "Reading the viral stories…"),
    h("div", { class: "skeleton", "aria-hidden": "true" }, h("span", {}), h("span", {}), h("span", {})),
  );
  answerFor(question).then(
    (response) => {
      if (signal.aborted) return;
      body.setAttribute("aria-busy", "false");
      body.replaceChildren(...answerNodes(response));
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

function answerNodes({ answer, sources }: AskResponse): Node[] {
  const text = h("div", { class: "answer" }, renderMarkdown(answer));
  if (sources.length === 0) return [text];
  const list = h("ol", { class: "sources" });
  const show = (count: number) =>
    list.replaceChildren(
      ...sources.slice(0, count).map((story) =>
        h(
          "li",
          {},
          titleLine(story, storyHref(story.id)),
          h("div", { class: "subtext" }, metaLine([plural(story.points, "point"), viralTag(story)])),
        ),
      ),
    );
  show(SOURCES_SHOWN);
  const nodes: Node[] = [
    text,
    h("h3", { class: "sources-head" }, `From ${plural(sources.length, "story", "stories")}, most similar first`),
    list,
  ];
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
