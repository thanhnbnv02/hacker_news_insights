export interface ViewContext {
  query: URLSearchParams;
  /** Aborted when the reader navigates away; late results must not render. */
  signal: AbortSignal;
  /** Render time, ms since epoch, for "3 hours ago". */
  now: number;
  /** Sets the browser tab title. */
  setTitle: (title: string) => void;
}
