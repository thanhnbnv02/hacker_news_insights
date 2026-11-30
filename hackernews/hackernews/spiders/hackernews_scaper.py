import logging
from datetime import date, datetime, timedelta, timezone
from typing import Any, AsyncIterator, Iterator
from urllib.parse import urlencode

import scrapy
from scrapy.http import Request, Response


class HackernewsScaperSpider(scrapy.Spider):
    name = "hackernews_scaper"
    allowed_domains = ["hn.algolia.com"]
    headers = {
        "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/jxl,image/avif,image/webp,image/apng,*/*;q=0.8",
        "user-agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36",
    }
    custom_settings = {
        "AUTOTHROTTLE_ENABLED": True,
        "CONCURRENT_REQUESTS": 16,
        "DOWNLOAD_DELAY": 0.25,
    }

    ROOT_URL = "https://hn.algolia.com/api/v1/search_by_date"

    # Dates are ISO 8601 and read as UTC unless they carry an offset.
    # Any of these can be overridden at run time without editing the file, e.g.
    #   scrapy crawl hackernews_scaper -a END_DATE=2026-11-21 -a MIN_AGE_HOURS=48
    START_DATE = "2025-01-01"
    # END_DATE:
    #   None / ""                 -> scrape right up to the moment the crawl starts
    #   "2026-11-21"              -> include that whole day (up to the next midnight UTC)
    #   "2026-11-21T12:00:00Z"    -> stop exactly at that instant
    END_DATE = None
    # Skip posts younger than this many hours (their points are still climbing).
    # 0 = no buffer, get everything up to now.
    MIN_AGE_HOURS = 0

    HIT_PER_PAGES = 1000  # algolia caps 1000 response per API request

    WINDOW_SECONDS = 24 * 3600  # seconds in one day

    def _build_request_url(
        self, start_timestamp: int, end_timestamp: int, current_page: int = 0
    ) -> str:
        """Build Request API for HackerNews Algolia"""
        url_params = {
            "tags": "story",
            "numericFilters": f"created_at_i>={start_timestamp},created_at_i<{end_timestamp}",
            "hitsPerPage": self.HIT_PER_PAGES,
            "page": current_page,
        }
        return f"{self.ROOT_URL}?{urlencode(url_params)}"

    def _window_request(self, start_timestamp: int, end_timestamp: int) -> Request:
        """Return a reusable HTTP Request that send API call to HN Algolia endpoint with flexible timestamp"""
        return Request(
            self._build_request_url(start_timestamp, end_timestamp),
            callback=self.parse,
            headers=self.headers,
            cb_kwargs={
                "start_timestamp": start_timestamp,
                "end_timestamp": end_timestamp,
            },
        )

    async def start(self) -> AsyncIterator[Request]:
        """Scrapy's standard Async Start function"""
        start_timestamp, end_timestamp = self._iso_dates_to_unix_timestamps()
        for window_start in range(start_timestamp, end_timestamp, self.WINDOW_SECONDS):
            window_end = min(window_start + self.WINDOW_SECONDS, end_timestamp)
            yield self._window_request(window_start, window_end)

    def parse(
        self, response: Response, start_timestamp: int, end_timestamp: int
    ) -> Iterator[dict[str, Any] | Request]:
        """scrapy's standard parse function that:
        - Check API response
        - Split API response into multiple small timestamp to bypass Algolia limit
        - Yield the scraped items"""
        try:
            json_api_response = response.json()
        except Exception as e:
            logging.error(f"Come across {e} while requesting data from the API")
            return

        if not json_api_response:
            logging.error(f"Empty API response received at {response.url}")
            return

        hits = json_api_response.get("hits")
        if not hits:
            logging.error(f"No items found at {response.url}")
            return

        if len(hits) >= self.HIT_PER_PAGES:
            if end_timestamp - start_timestamp > 1:
                mid_timestamp = (start_timestamp + end_timestamp) // 2
                yield self._window_request(start_timestamp, mid_timestamp)
                yield self._window_request(mid_timestamp, end_timestamp)
                return
            # Only reached when a 1-second window is still full
            logging.warning(
                f"1-second window still full for {start_timestamp}, keeping the first 1000"
            )

        for hit in hits:
            yield {
                "id": hit.get("objectID", ""),
                "title": hit.get("title"),
                "url": hit.get("url"),
                "points": hit.get("points"),
                "num_comments": hit.get("num_comments"),
                "author": hit.get("author"),
                "created_at_i": hit.get("created_at_i"),
                "tags": hit.get("_tags"),
            }

    @staticmethod
    def _parse_datetime(value: str) -> datetime:
        """Parse an ISO 8601 string. Values without an offset are treated as UTC;
        values with an offset keep it."""
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _resolve_end(self, now: datetime) -> datetime:
        """Work out the (exclusive) end of the crawl, never later than now."""
        if not self.END_DATE:
            end_dt = now
        else:
            try:
                day = date.fromisoformat(self.END_DATE)
            except ValueError:
                # Full datetime given: use it exactly as written
                end_dt = self._parse_datetime(self.END_DATE)
            else:
                # Bare date given: the API filter is created_at_i < end, so move to
                # the following midnight to keep the whole day
                end_dt = datetime(
                    day.year, day.month, day.day, tzinfo=timezone.utc
                ) + timedelta(days=1)

        latest_allowed = now - timedelta(hours=float(self.MIN_AGE_HOURS or 0))
        return min(end_dt, latest_allowed)

    def _iso_dates_to_unix_timestamps(self) -> tuple[int, int]:
        """Helper: Convert START_DATE / END_DATE to UNIX timestamps
        for API call to HN's Algolia endpoints"""
        now = datetime.now(timezone.utc)

        start_dt = self._parse_datetime(self.START_DATE)
        end_dt = self._resolve_end(now)

        start_timestamp = int(start_dt.timestamp())
        end_timestamp = int(end_dt.timestamp())

        if end_timestamp <= start_timestamp:
            raise ValueError(
                f"Nothing to scrape: start {start_dt.isoformat()} is not before "
                f"end {end_dt.isoformat()}. Double-check START_DATE / END_DATE / MIN_AGE_HOURS."
            )

        logging.info(
            f"Scraping stories from {start_dt.isoformat()} to {end_dt.isoformat()} (end exclusive)"
        )
        return start_timestamp, end_timestamp
