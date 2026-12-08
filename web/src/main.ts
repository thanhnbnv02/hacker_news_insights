import "./style.css";
import { icon } from "./components";
import { h } from "./dom";
import { matchRoute, startRouter, type Route } from "./router";
import { askView } from "./views/ask";
import type { ViewContext } from "./views/context";
import { howView } from "./views/how";
import { predictView } from "./views/predict";
import { storyView } from "./views/story";

const SITE = "HN Insights";

const NAV: { label: string; href: string; routes: Route["name"][] }[] = [
  { label: "Predict", href: "/", routes: ["predict", "story"] },
  { label: "How it works", href: "/how-it-works", routes: ["how"] },
  { label: "Ask HN", href: "/ask", routes: ["ask"] },
];

/** Which nav entry the current URL belongs to. */
export function activeNav(pathname: string): string | null {
  const route = matchRoute(pathname).name;
  return NAV.find((item) => item.routes.includes(route))?.label ?? null;
}

export function mountApp(root: HTMLElement): void {
  const navLinks = NAV.map((item) => h("a", { href: item.href }, item.label));
  const main = h("main", { id: "main" });

  root.replaceChildren(
    h("a", { href: "#main", class: "skip" }, "Skip to content"),
    h(
      "header",
      { class: "topbar" },
      h(
        "div",
        { class: "topbar-inner" },
        h(
          "a",
          { href: "/", class: "brand" },
          h("span", { class: "mark", "aria-hidden": "true" }, icon("trend", 18)),
          h("span", { class: "brand-name" }, SITE),
          h("span", { class: "brand-tag" }, "Predicting virality"),
        ),
        h("nav", { class: "tabs", "aria-label": "Sections" }, ...navLinks),
      ),
    ),
    main,
    h(
      "footer",
      { class: "footer" },
      h(
        "p",
        {},
        h("strong", {}, "Viral = more than 100 points"),
        " on Hacker News. The virality score ranks stories; it is not a % chance.",
      ),
      h(
        "p",
        { class: "footer-small" },
        "HN Insights is an independent project and is not affiliated with Hacker News or Y Combinator. Story data comes from public ",
        h("a", { href: "https://news.ycombinator.com/", target: "_blank", rel: "noopener noreferrer" }, "Hacker News"),
        " listings.",
      ),
    ),
  );

  let controller = new AbortController();

  startRouter(({ restoreScroll }) => {
    controller.abort();
    controller = new AbortController();
    const active = activeNav(location.pathname);
    navLinks.forEach((link, index) => {
      const current = NAV[index].label === active;
      link.classList.toggle("active", current);
      if (current) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    const context: ViewContext = {
      query: new URLSearchParams(location.search),
      signal: controller.signal,
      now: Date.now(),
      setTitle: (title) => {
        document.title = `${title} | ${SITE}`;
      },
    };
    const route = matchRoute(location.pathname);
    document.title = `${SITE} | Predicting Virality`;
    let done: Promise<void> | void = undefined;
    switch (route.name) {
      case "predict":
        done = predictView(main, context);
        break;
      case "story":
        done = storyView(main, route.id, context);
        break;
      case "how":
        howView(main, context);
        break;
      case "ask":
        context.setTitle("Ask HN");
        askView(main, context);
        break;
      default:
        main.replaceChildren(h("p", { class: "notice notice-muted" }, "No such page. ", h("a", { href: "/" }, "Back to stories.")));
    }
    if (restoreScroll !== null) {
      const signal = controller.signal;
      void Promise.resolve(done).then(() => {
        if (!signal.aborted) window.scrollTo(0, restoreScroll);
      });
    }
  });
}

const root = document.getElementById("app");
if (root) mountApp(root);
