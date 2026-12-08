export type Route =
  | { name: "predict" }
  | { name: "story"; id: string }
  | { name: "how" }
  | { name: "ask" }
  | { name: "notFound" };

export function matchRoute(pathname: string): Route {
  const path = pathname.length > 1 ? pathname.replace(/\/+$/, "") : pathname;
  if (path === "/" || path === "") return { name: "predict" };
  if (path === "/how-it-works") return { name: "how" };
  if (path === "/ask") return { name: "ask" };
  const story = /^\/story\/([^/]+)$/.exec(path);
  if (story) return { name: "story", id: decodeURIComponent(story[1]) };
  return { name: "notFound" };
}

type Render = (options: { restoreScroll: number | null }) => void;

let render: Render = () => {};

/** Go to an in-app URL without reloading, remembering where the reader had scrolled. */
export function navigate(href: string): void {
  history.replaceState({ ...history.state, scrollY: window.scrollY }, "");
  history.pushState({ scrollY: 0 }, "", href);
  render({ restoreScroll: 0 });
}

/** Take over same-origin link clicks and back/forward. */
export function startRouter(onRender: Render): void {
  render = onRender;
  history.scrollRestoration = "manual";
  document.addEventListener("click", (event) => {
    if (event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = (event.target as Element | null)?.closest?.("a");
    if (!link || link.target || link.hasAttribute("download")) return;
    const url = new URL(link.href, location.href);
    if (url.origin !== location.origin) return;
    const samePage = url.pathname + url.search === location.pathname + location.search;
    if (samePage && url.hash) return; // an in-page anchor, such as the skip link
    event.preventDefault();
    if (url.pathname + url.search !== location.pathname + location.search) {
      navigate(url.pathname + url.search);
    }
  });
  window.addEventListener("popstate", (event) => {
    render({ restoreScroll: event.state?.scrollY ?? 0 });
  });
  render({ restoreScroll: history.state?.scrollY ?? null });
}
