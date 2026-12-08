import "./style.css";
import { h } from "./dom";
import { matchRoute, startRouter } from "./router";
import { askView } from "./views/ask";
import type { ViewContext } from "./views/context";
import { storiesView } from "./views/stories";
import { storyView } from "./views/story";

const SITE = "HN Viral";

const NAV = [
  { label: "Stories", href: "/" },
  { label: "Ask", href: "/ask" },
] as const;

/** Which nav entry the current URL belongs to. */
export function activeNav(pathname: string): string | null {
  const route = matchRoute(pathname);
  if (route.name === "ask") return "Ask";
  if (route.name === "stories" || route.name === "story") return "Stories";
  return null;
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
        h("a", { href: "/", class: "brand" }, h("span", { class: "mark", "aria-hidden": "true" }, "V"), h("span", {}, SITE)),
        h("nav", { class: "topnav", "aria-label": "Sections" }, ...navLinks),
      ),
    ),
    main,
    h(
      "footer",
      { class: "footer" },
      h(
        "p",
        {},
        "A story is viral once it has more than 100 points after 3 days. Until then the model guesses, ",
        "and its score ranks stories without being a calibrated chance. Stories from ",
        h("a", { href: "https://news.ycombinator.com/", target: "_blank", rel: "noopener noreferrer" }, "Hacker News"),
        ".",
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
    document.title = SITE;
    let done: Promise<void> | void = undefined;
    switch (route.name) {
      case "stories":
        done = storiesView(main, context);
        break;
      case "story":
        done = storyView(main, route.id, context);
        break;
      case "ask":
        context.setTitle("Ask");
        askView(main, context);
        break;
      default:
        main.replaceChildren(h("p", { class: "muted" }, "No such page. ", h("a", { href: "/" }, "Back to the stories.")));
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
