import { eyebrow, icon, statusBadge } from "../components";
import { h } from "../dom";
import { STATUSES, STATUS_MEANING } from "../status";
import type { ViewContext } from "./context";

/** The "How it works" page, with the same three cards as the Streamlit frontend. */
export function howView(main: HTMLElement, { setTitle }: ViewContext): void {
  setTitle("How it works");
  main.replaceChildren(
    h(
      "header",
      { class: "hero" },
      eyebrow("HN Insights"),
      h("h1", {}, "How it works"),
      h(
        "p",
        { class: "lede" },
        h("strong", {}, "Viral = more than 100 points"),
        " on Hacker News. Our model scores new stories before the votes roll in.",
      ),
    ),
    h(
      "div",
      { class: "how-grid" },
      h(
        "section",
        { class: "how-card how-score", "aria-labelledby": "how-score" },
        h("h2", { id: "how-score" }, icon("gauge", 18), "The score (0.00 – 1.00)"),
        h(
          "div",
          { class: "scale", role: "img", "aria-label": "Scale from 0.00, quiet, to 1.00, strong" },
          h("div", { class: "scale-ends" }, h("span", {}, "0.00 · Quiet"), h("span", {}, "1.00 · Strong")),
          h("div", { class: "scale-track" }, h("span", { class: "scale-fill" })),
          h("div", { class: "scale-ticks", "aria-hidden": "true" }, h("span", {}), h("span", {}), h("span", {}), h("span", {}), h("span", {})),
        ),
        h("p", {}, "Ranks viral signals from the headline, site, timing & author."),
        h("p", {}, h("strong", {}, "Not a % chance:"), " 0.60 ≠ 60%."),
      ),
      h(
        "section",
        { class: "how-card how-status", "aria-labelledby": "how-status" },
        h("h2", { id: "how-status" }, icon("tag", 18), "Status labels"),
        h(
          "dl",
          { class: "status-list" },
          ...STATUSES.flatMap((status) => [h("dt", {}, statusBadge(status)), h("dd", {}, STATUS_MEANING[status])]),
        ),
      ),
      h(
        "section",
        { class: "how-card how-explore", "aria-labelledby": "how-explore" },
        h("h2", { id: "how-explore" }, icon("chat", 18), "Explore & Ask HN"),
        h(
          "ul",
          { class: "how-steps" },
          h(
            "li",
            {},
            icon("search", 18),
            h("span", {}, h("strong", {}, h("a", { href: "/" }, "Click any story")), " in ", h("em", {}, "Predict"), " to see what pushed its score up or down."),
          ),
          h(
            "li",
            {},
            icon("chat", 18),
            h("span", {}, h("strong", {}, h("a", { href: "/ask" }, "Ask HN")), " chats with stories over 100 points from the last 14 days."),
          ),
        ),
      ),
    ),
  );
}
