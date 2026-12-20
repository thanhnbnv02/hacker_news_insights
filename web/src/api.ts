import type { AskResponse, StoryDetail, StorySummary } from "./types";

/** Same-origin /api by default (proxied by Vite); set VITE_API_URL to call a deployed API. */
const API_URL = (import.meta.env.VITE_API_URL ?? "/api").replace(/\/+$/, "");

/** Must match AskRequest.question's max_length in api/fast.py. */
export const MAX_QUESTION_LENGTH = 500;

export class ApiError extends Error {
  /** HTTP status, or 0 when the API could not be reached. */
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  let response: Response;
  try {
    response = await fetch(API_URL + path, {
      ...init,
      headers: { accept: "application/json", ...init.headers },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, "Could not reach the API.");
  }
  if (!response.ok) {
    throw new ApiError(response.status, await readDetail(response));
  }
  return (await response.json()) as T;
}

/** FastAPI puts a string `detail` on HTTPExceptions; anything else falls back to the status text. */
async function readDetail(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // Not JSON (a bare 500, a proxy error page).
  }
  return response.statusText || `HTTP ${response.status}`;
}

let storiesCache: Promise<StorySummary[]> | null = null;

/** The last 24 h of scored stories, newest first; fetched once per page load. */
export function getStories(): Promise<StorySummary[]> {
  if (!storiesCache) {
    storiesCache = request<StorySummary[]>("/stories");
    storiesCache.catch(() => {
      storiesCache = null;
    });
  }
  return storiesCache;
}

export function getStory(id: string): Promise<StoryDetail> {
  return request<StoryDetail>(`/stories/${encodeURIComponent(id)}`);
}

export function askQuestion(question: string): Promise<AskResponse> {
  return request<AskResponse>("/ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

/** A sentence for the reader, by what went wrong. */
export function describeError(error: unknown): string {
  if (!(error instanceof ApiError)) return "Something went wrong.";
  switch (error.status) {
    case 0:
      return "Could not reach the API. Is it running?";
    case 404:
      return "This story is not scored. It may be older than the scoring window.";
    case 422:
      return `Questions must be 1 to ${MAX_QUESTION_LENGTH} characters.`;
    case 502:
      return "The answering service failed. Try again in a moment.";
    case 503:
      // The API says what is missing: the job's files or the OpenRouter key.
      return `${error.message.charAt(0).toUpperCase()}${error.message.slice(1)}.`;
    default:
      return `The API answered ${error.status} (${error.message}).`;
  }
}

/** Test hook: forget the cached story list. */
export function clearCache(): void {
  storiesCache = null;
}
