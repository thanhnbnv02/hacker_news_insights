"""Leakage-safe Phase 1 feature engineering for Hacker News stories.

The public :func:`build_features` function accepts raw Algolia snapshot rows
and returns a feature-only DataFrame with the input's index and row order. It
owns timestamp parsing and chronological processing, so callers do not depend
on notebook state. Outcome-derived histories only use stories settled at least
three days before the story being scored.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, issparse
from sentence_transformers import SentenceTransformer
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Public defaults and model contract.
HIT_THRESHOLD = 100
SETTLE_LAG = pd.Timedelta(days=3)
SMOOTHING_M = 10.0
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
MISSING_KEY_SENTINELS = ("none", "no_url", "[deleted]")
LEAKAGE_COLUMNS = frozenset({"points", "num_comments", "y", "is_hit"})

# Prefix order matters: HN Who has to be recognized before Ask HN.
PREFIX_PATTERNS: dict[str, str] = {
    "HN Who": r"ask hn\s*:?\s*(?:who is hiring|who wants to be hired|freelancer\?\s*seeker of freelancer)",
    "Show HN": r"show hn\b",
    "Ask HN": r"ask hn\b",
    "Tell HN": r"tell hn\b",
    "Launch HN": r"launch hn\b",
}
TAG_PATTERNS: dict[str, str] = {
    "year": r"\((?:19|20)\d{2}\)",
    "video": r"\[video\]",
    "pdf": r"\[pdf\]",
}

# Keyword order determines deterministic main_topic tie-breaking.
TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Obituary": [
        "dies",
        "died",
        "has died",
        "passed away",
        "dead at",
        "obituary",
        "in memoriam",
        "r.i.p",
    ],
    "AI/ML": [
        "ai",
        "a.i",
        "llm",
        "llms",
        "gpt",
        "gpt-4",
        "gpt-5",
        "chatgpt",
        "openai",
        "anthropic",
        "claude",
        "gemini",
        "llama",
        "mistral",
        "deepseek",
        "copilot",
        "mcp",
        "agentic",
        "machine learning",
        "deep learning",
        "neural",
        "neural network",
        "transformer",
        "transformers",
        "diffusion",
        "artificial intelligence",
        "ai model",
        "ai models",
        "language model",
        "language models",
        "ai agent",
        "ai agents",
        "coding agent",
        "coding agents",
        "prompt engineering",
        "prompt injection",
        "system prompt",
        "inference",
        "rag",
        "chatbot",
        "embeddings",
        "fine-tuning",
        "stable diffusion",
        "midjourney",
        "robot",
        "robots",
        "robotics",
        "vibe coding",
    ],
    "Crypto": [
        "bitcoin",
        "crypto",
        "cryptocurrency",
        "blockchain",
        "ethereum",
        "nft",
        "nfts",
        "web3",
        "stablecoin",
        "coinbase",
        "ftx",
        "solana",
    ],
    "Security": [
        "security",
        "vulnerability",
        "vulnerabilities",
        "exploit",
        "hack",
        "hacked",
        "hackers",
        "breach",
        "malware",
        "ransomware",
        "encryption",
        "encrypted",
        "privacy",
        "cve",
        "phishing",
        "password",
        "passwords",
        "surveillance",
        "leak",
        "leaked",
        "attack",
        "attacks",
        "backdoor",
        "spyware",
        "zero-day",
        "tracking",
        "secure",
        "cyber",
        "cybersecurity",
    ],
    "Programming": [
        "python",
        "rust",
        "javascript",
        "typescript",
        "java",
        "golang",
        "haskell",
        "lisp",
        "zig",
        "kotlin",
        "swift",
        "ruby",
        "rails",
        "php",
        "elixir",
        "erlang",
        "ocaml",
        "scala",
        "clojure",
        "compiler",
        "programming",
        "programmer",
        "programmers",
        "code",
        "coding",
        "api",
        "apis",
        "library",
        "framework",
        "algorithm",
        "algorithms",
        "debugging",
        "debugger",
        "refactor",
        "refactoring",
        "functional",
        "programming language",
        "type system",
        "type checker",
        "syntax",
        "developer",
        "developers",
        "dev",
        "software engineering",
        "unit tests",
        "memory leak",
        "memory safety",
        "parser",
        "interpreter",
        "runtime",
        "sdk",
        "regex",
    ],
    "Dev Tools": [
        "git",
        "github",
        "gitlab",
        "terminal",
        "cli",
        "editor",
        "vim",
        "neovim",
        "emacs",
        "vscode",
        "vs code",
        "ide",
        "markdown",
        "shell",
        "bash",
        "zsh",
        "command line",
        "command-line",
        "npm",
        "package manager",
        "linter",
        "devtools",
    ],
    "Web": [
        "web",
        "browser",
        "browsers",
        "css",
        "html",
        "react",
        "frontend",
        "website",
        "websites",
        "chrome",
        "firefox",
        "safari",
        "http",
        "wasm",
        "webassembly",
        "node",
        "nodejs",
        "url",
        "dns",
        "internet",
        "search engine",
        "seo",
        "cloudflare",
        "cdn",
    ],
    "Infra/DevOps": [
        "linux",
        "kubernetes",
        "k8s",
        "docker",
        "aws",
        "cloud",
        "server",
        "servers",
        "serverless",
        "database",
        "databases",
        "postgres",
        "postgresql",
        "sqlite",
        "sql",
        "mysql",
        "redis",
        "devops",
        "outage",
        "unix",
        "kernel",
        "infrastructure",
        "storage",
        "network",
        "networking",
        "protocol",
        "distributed",
        "backup",
        "self-hosted",
        "self-hosting",
        "datacenter",
        "data center",
        "scale",
        "scaling",
        "latency",
    ],
    "Data": [
        "data",
        "dataset",
        "datasets",
        "analytics",
        "analysis",
        "visualization",
        "statistics",
        "pandas",
        "spreadsheet",
        "excel",
        "dashboard",
        "etl",
        "big data",
    ],
    "OS/Platforms": [
        "windows",
        "macos",
        "mac",
        "ios",
        "android",
        "iphone",
        "ipad",
        "apple watch",
        "operating system",
        "desktop",
        "mobile",
        "app store",
        "play store",
        "smartphone",
        "phone",
        "phones",
    ],
    "Hardware": [
        "hardware",
        "chip",
        "chips",
        "cpu",
        "cpus",
        "gpu",
        "gpus",
        "arm",
        "risc-v",
        "semiconductor",
        "semiconductors",
        "raspberry pi",
        "arduino",
        "fpga",
        "battery",
        "batteries",
        "laptop",
        "laptops",
        "tsmc",
        "intel",
        "amd",
        "processor",
        "keyboard",
        "usb",
        "ssd",
        "electronics",
        "3d printing",
        "3d printer",
        "display",
        "screen",
        "sensor",
        "device",
        "devices",
    ],
    "Open Source": [
        "open source",
        "open-source",
        "oss",
        "foss",
        "license",
        "licensing",
        "gpl",
        "mit license",
        "open-sourced",
        "open-sourcing",
        "self-host",
    ],
    "Startups": [
        "startup",
        "startups",
        "founder",
        "founders",
        "vc",
        "vcs",
        "funding",
        "raises",
        "raised",
        "yc",
        "y combinator",
        "ipo",
        "acquisition",
        "acquires",
        "acquired",
        "saas",
        "revenue",
        "valuation",
        "investors",
        "seed",
        "series a",
        "bootstrapped",
        "mrr",
        "customers",
    ],
    "Big Tech": [
        "google",
        "apple",
        "microsoft",
        "amazon",
        "meta",
        "facebook",
        "tesla",
        "nvidia",
        "twitter",
        "netflix",
        "uber",
        "layoffs",
        "ceo",
        "antitrust",
        "musk",
        "elon",
        "zuckerberg",
        "bezos",
        "instagram",
        "whatsapp",
        "tiktok",
        "x.com",
        "samsung",
        "ibm",
        "oracle",
        "spacex",
        "bytedance",
        "alphabet",
    ],
    "Space": [
        "space",
        "nasa",
        "rocket",
        "rockets",
        "mars",
        "moon",
        "lunar",
        "satellite",
        "satellites",
        "starship",
        "orbit",
        "telescope",
        "astronomy",
        "astronaut",
        "astronauts",
        "esa",
        "jwst",
        "asteroid",
        "galaxy",
        "universe",
        "black hole",
        "starlink",
    ],
    "Science": [
        "science",
        "scientist",
        "scientists",
        "research",
        "researchers",
        "study",
        "studies",
        "physics",
        "biology",
        "chemistry",
        "quantum",
        "brain",
        "dna",
        "gene",
        "genes",
        "genetic",
        "math",
        "mathematics",
        "mathematician",
        "theory",
        "theorem",
        "evolution",
        "species",
        "fossil",
        "cells",
        "molecule",
        "particle",
        "experiment",
        "discovered",
        "discovery",
        "archaeologists",
        "ancient",
        "ocean",
        "animals",
        "bacteria",
    ],
    "Health/Medicine": [
        "health",
        "medical",
        "medicine",
        "cancer",
        "disease",
        "diseases",
        "drug",
        "drugs",
        "fda",
        "vaccine",
        "vaccines",
        "covid",
        "covid-19",
        "coronavirus",
        "virus",
        "pandemic",
        "patients",
        "hospital",
        "doctors",
        "diet",
        "food",
        "obesity",
        "alzheimer",
        "alzheimer's",
        "mental health",
        "depression",
        "exercise",
        "heart disease",
        "heart attack",
        "treatment",
        "therapy",
        "aging",
        "longevity",
        "nutrition",
        "ozempic",
        "sleep apnea",
        "sleep deprivation",
    ],
    "Energy/Climate": [
        "energy",
        "solar",
        "nuclear",
        "oil",
        "natural gas",
        "electric",
        "electricity",
        "ev",
        "evs",
        "battery storage",
        "climate",
        "climate change",
        "carbon",
        "emissions",
        "renewable",
        "renewables",
        "wind power",
        "power grid",
        "fusion",
        "coal",
        "heat pump",
        "heat pumps",
        "heatwave",
        "drinking water",
        "global warming",
        "hydrogen",
        "environment",
        "pollution",
    ],
    "Transport": [
        "car",
        "cars",
        "self-driving",
        "autonomous",
        "waymo",
        "vehicle",
        "vehicles",
        "flight",
        "flights",
        "airline",
        "airlines",
        "boeing",
        "airbus",
        "plane",
        "planes",
        "aircraft",
        "drone",
        "drones",
        "train",
        "trains",
        "rail",
        "bike",
        "bikes",
        "traffic",
        "transit",
    ],
    "Politics/World": [
        "government",
        "congress",
        "senate",
        "election",
        "elections",
        "trump",
        "biden",
        "obama",
        "president",
        "white house",
        "china",
        "chinese",
        "russia",
        "russian",
        "ukraine",
        "iran",
        "israel",
        "india",
        "eu",
        "europe",
        "european",
        "uk",
        "u.s",
        "usa",
        "america",
        "american",
        "americans",
        "war",
        "military",
        "pentagon",
        "democracy",
        "police",
        "immigration",
        "nato",
        "germany",
        "japan",
        "canada",
        "france",
        "california",
        "taiwan",
        "fbi",
        "nsa",
        "cia",
        "doge",
    ],
    "Law/Regulation": [
        "law",
        "laws",
        "court",
        "courts",
        "lawsuit",
        "sues",
        "sued",
        "judge",
        "regulation",
        "regulations",
        "regulators",
        "policy",
        "ban",
        "bans",
        "banned",
        "patent",
        "patents",
        "copyright",
        "gdpr",
        "ftc",
        "doj",
        "supreme court",
        "legal",
        "illegal",
        "rights",
        "censorship",
    ],
    "Economy/Finance": [
        "economy",
        "economic",
        "economics",
        "market",
        "markets",
        "stock",
        "stocks",
        "inflation",
        "tax",
        "taxes",
        "tariff",
        "tariffs",
        "money",
        "price",
        "prices",
        "pricing",
        "cost",
        "costs",
        "bank",
        "banks",
        "banking",
        "finance",
        "financial",
        "interest rates",
        "recession",
        "debt",
        "billion",
        "million",
        "trade",
        "payments",
        "housing",
        "rent",
        "wealth",
        "income",
        "investing",
        "stripe",
        "fintech",
    ],
    "Career/Work": [
        "job",
        "jobs",
        "career",
        "careers",
        "hiring",
        "interview",
        "interviews",
        "remote",
        "salary",
        "salaries",
        "manager",
        "managers",
        "management",
        "engineers",
        "engineer",
        "productivity",
        "work",
        "working",
        "workers",
        "employees",
        "office",
        "team",
        "teams",
        "resume",
        "freelance",
        "burnout",
        "hire",
        "fired",
        "leadership",
        "meetings",
    ],
    "Media/Culture": [
        "music",
        "art",
        "artist",
        "artists",
        "book",
        "books",
        "film",
        "films",
        "movie",
        "movies",
        "youtube",
        "podcast",
        "spotify",
        "tv",
        "television",
        "news",
        "journalism",
        "media",
        "social media",
        "reddit",
        "wikipedia",
        "novel",
        "writing",
        "writer",
        "reading",
        "blog",
        "blogging",
        "photography",
        "photo",
        "photos",
        "video",
        "videos",
        "audio",
        "radio",
        "culture",
        "history",
        "historical",
        "museum",
        "magazine",
        "newsletter",
        "comics",
        "anime",
        "poetry",
        "fiction",
        "sci-fi",
        "mastodon",
        "bluesky",
        "substack",
    ],
    "Education": [
        "education",
        "school",
        "schools",
        "students",
        "student",
        "university",
        "universities",
        "college",
        "teaching",
        "teachers",
        "learn",
        "learning",
        "course",
        "courses",
        "tutorial",
        "guide",
        "kids",
        "children",
        "phd",
        "stanford",
        "harvard",
        "explained",
        "introduction",
        "beginners",
    ],
    "Design/UX": [
        "design",
        "designer",
        "designers",
        "ux",
        "ui",
        "font",
        "fonts",
        "typography",
        "figma",
        "interface",
        "color",
        "colors",
        "icons",
        "usability",
        "accessibility",
        "visual",
        "interactive",
        "animation",
    ],
    "Gaming": [
        "game",
        "games",
        "gaming",
        "nintendo",
        "steam",
        "playstation",
        "xbox",
        "chess",
        "puzzle",
        "minecraft",
        "doom",
        "retro",
        "emulator",
        "gamedev",
        "game engine",
        "multiplayer",
    ],
    "Apps/Tools": [
        "app",
        "apps",
        "tool",
        "tools",
        "software",
        "platform",
        "extension",
        "plugin",
        "plugins",
        "generator",
        "tracker",
        "converter",
        "calculator",
        "alternative",
        "built",
        "build",
        "building",
        "launch",
        "launches",
        "released",
        "release",
        "version",
        "beta",
        "service",
        "product",
        "notes",
        "email",
        "calendar",
        "chat",
        "automation",
        "workflow",
        "template",
        "templates",
        "bot",
        "utility",
        "system",
        "systems",
    ],
}
FALLBACK_TOPIC = "Apps/Tools"
TOPIC_REGEX = {
    topic: r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b"
    for topic, words in TOPIC_KEYWORDS.items()
}
TOPIC_COLUMN_NAMES = {
    topic: re.sub(r"[^a-z0-9]+", "_", topic.casefold()).strip("_")
    for topic in TOPIC_KEYWORDS
}
TOPIC_STRIP_REGEX = (
    r"^(?:"
    + "|".join(pattern for name, pattern in PREFIX_PATTERNS.items() if name != "HN Who")
    + r")\s*:?\s*|"
    + "|".join(TAG_PATTERNS.values())
)

URL_ORIGIN: dict[str, list[str]] = {
    "App Store": [
        "apps.apple.com",
        "play.google.com",
        "chromewebstore.google.com",
        "addons.mozilla.org",
        "marketplace.visualstudio.com",
        "producthunt.com",
    ],
    "Package Registry": [
        "npmjs.com",
        "pypi.org",
        "crates.io",
        "pkg.go.dev",
        "rubygems.org",
        "hub.docker.com",
        "packagist.org",
        "nuget.org",
    ],
    "Code Repo": [
        "github.com",
        "gitlab.com",
        "codeberg.org",
        "sr.ht",
        "bitbucket.org",
        "sourceforge.net",
        "gitee.com",
    ],
    "AI Hub": ["huggingface.co", "replicate.com", "kaggle.com", "paperswithcode.com"],
    "Academic": [
        "arxiv.org",
        "doi.org",
        "acm.org",
        "ieee.org",
        "nature.com",
        "science.org",
        "sciencedirect.com",
        "springer.com",
        "researchgate.net",
        "biorxiv.org",
        "medrxiv.org",
        "ncbi.nlm.nih.gov",
        "pnas.org",
        "cell.com",
        "thelancet.com",
        "nejm.org",
        "plos.org",
        "openreview.net",
        "semanticscholar.org",
        "ssrn.com",
        "edu",
        "edu.*",
        "ac.*",
    ],
    "Video": [
        "youtube.com",
        "youtu.be",
        "vimeo.com",
        "twitch.tv",
        "tiktok.com",
        "dailymotion.com",
    ],
    "Social/Forum": [
        "twitter.com",
        "x.com",
        "reddit.com",
        "news.ycombinator.com",
        "bsky.app",
        "mastodon.social",
        "lemmy.ml",
        "lemmy.world",
        "linkedin.com",
        "threads.net",
        "facebook.com",
        "instagram.com",
        "lobste.rs",
        "stackoverflow.com",
        "stackexchange.com",
        "quora.com",
        "discord.com",
        "discourse.org",
        "tildes.net",
    ],
    "Static Hosting": [
        "github.io",
        "gitlab.io",
        "pages.dev",
        "netlify.app",
        "vercel.app",
        "notion.site",
        "fly.dev",
        "onrender.com",
        "herokuapp.com",
        "replit.app",
        "surge.sh",
        "glitch.me",
    ],
    "Blog Platform": [
        "medium.com",
        "substack.com",
        "dev.to",
        "hashnode.dev",
        "wordpress.com",
        "blogspot.com",
        "ghost.io",
        "bearblog.com",
        "write.as",
        "tumblr.com",
        "posthaven.com",
        "micro.blog",
    ],
    "Wiki/Docs": [
        "wikipedia.org",
        "wikimedia.org",
        "docs.google.com",
        "readthedocs.io",
        "readthedocs.org",
        "gitbook.io",
        "developer.mozilla.org",
        "archive.org",
        "archive.ph",
        "archive.is",
    ],
    "Big Tech": [
        "blog.google",
        "googleblog.com",
        "research.google",
        "apple.com",
        "microsoft.com",
        "engineering.fb.com",
        "ai.meta.com",
        "aws.amazon.com",
        "openai.com",
        "anthropic.com",
        "deepmind.google",
        "blog.cloudflare.com",
        "netflixtechblog.com",
        "nvidia.com",
    ],
    "News/Magazine": [
        "nytimes.com",
        "theguardian.com",
        "bbc.com",
        "bbc.co.uk",
        "reuters.com",
        "bloomberg.com",
        "wsj.com",
        "washingtonpost.com",
        "cnn.com",
        "cnbc.com",
        "apnews.com",
        "npr.org",
        "ft.com",
        "economist.com",
        "theatlantic.com",
        "newyorker.com",
        "axios.com",
        "politico.com",
        "theverge.com",
        "arstechnica.com",
        "techcrunch.com",
        "wired.com",
        "theregister.com",
        "404media.co",
        "engadget.com",
        "zdnet.com",
        "businessinsider.com",
        "forbes.com",
        "fortune.com",
        "vice.com",
        "vox.com",
        "qz.com",
        "theinformation.com",
        "semafor.com",
        "scitechdaily.com",
        "phys.org",
        "sciencedaily.com",
        "newscientist.com",
        "quantamagazine.org",
        "scientificamerican.com",
        "nautil.us",
        "aeon.co",
        "technologyreview.com",
        "hackster.io",
        "cnx-software.com",
        "tomshardware.com",
        "anandtech.com",
        "phoronix.com",
        "lwn.net",
        "venturebeat.com",
        "thenextweb.com",
        "restofworld.org",
        "propublica.org",
        "latimes.com",
        "nbcnews.com",
        "cbsnews.com",
        "abcnews.go.com",
        "aljazeera.com",
        "dw.com",
        "spiegel.de",
        "lemonde.fr",
        "japantimes.co.jp",
        "scmp.com",
        "theconversation.com",
        "bleepingcomputer.com",
        "krebsonsecurity.com",
        "theintercept.com",
        "slate.com",
        "time.com",
        "usatoday.com",
        "independent.co.uk",
        "telegraph.co.uk",
    ],
    "Government": [
        "gov",
        "gov.*",
        "gob.*",
        "gouv.fr",
        "bund.de",
        "europa.eu",
        "mil",
        "gc.ca",
    ],
}
URL_ORIGIN_REGEX = {
    origin: r"(?:^|\.)(?:"
    + "|".join(re.escape(domain).replace(r"\*", "[a-z]{2}") for domain in domains)
    + r")$"
    for origin, domains in URL_ORIGIN.items()
}

TIME_FEATURES = ["hour", "dow"]
TIME_CATEGORIES = [np.arange(24), np.arange(7)]
NUMERIC_FEATURES = [
    "is_hn_who",
    "title_len",
    "title_words",
    "caps_ratio",
    "is_question",
    "has_number",
    "has_url",
    "url_path_depth",
    "url_is_homepage",
    "url_year",
    "url_is_pdf",
    "queue_1h",
    "queue_6h",
    "same_domain_today",
    "same_url_today",
    "same_author_today",
    "author_post_count",
    "author_recency",
    "author_days_active",
    "author_is_new",
    "author_settled_posts",
    "author_hit_rate",
    "author_mean_log_points",
    "author_ever_viral",
    "domain_n_posts",
    "domain_hit_rate",
    "url_n_prior_posts",
    "hours_since_url_first_posted",
    "url_best_prior_points",
    *[f"topic_{name}" for name in TOPIC_COLUMN_NAMES.values()],
]
CATEGORICAL_FEATURES = [
    "prefix",
    "title_tag",
    "main_topic",
    "url_domain",
    "url_tld",
    "url_origin",
]
TEXT_FEATURE = "title"
MODEL_FEATURE_COLUMNS = [
    TEXT_FEATURE,
    *NUMERIC_FEATURES,
    *TIME_FEATURES,
    *CATEGORICAL_FEATURES,
]
AUXILIARY_FEATURE_COLUMNS = ["domain"]
ALLOWED_FEATURE_COLUMNS = frozenset(
    [*MODEL_FEATURE_COLUMNS, *AUXILIARY_FEATURE_COLUMNS]
)


def _get_utc_times(
    data: pd.DataFrame,
    time_col: str,
    *,
    allow_missing: bool = False,
) -> pd.Series:
    """Return validated UTC timestamps without modifying ``data``."""
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if time_col not in data.columns:
        raise KeyError(f"required time column {time_col!r} is missing")

    times = data[time_col]
    timezone_aware = isinstance(times.dtype, pd.DatetimeTZDtype)
    if isinstance(times.dtype, pd.ArrowDtype):
        arrow_type = times.dtype.pyarrow_dtype
        timezone_aware = (
            getattr(arrow_type, "unit", None) in {"s", "ms", "us", "ns"}
            and getattr(arrow_type, "tz", None) is not None
        )
    if not timezone_aware:
        raise TypeError(f"{time_col!r} must contain timezone-aware datetimes")
    if times.isna().any() and not allow_missing:
        raise ValueError(f"{time_col!r} cannot contain missing timestamps")

    utc_values = (
        times.dt.tz_convert("UTC").dt.as_unit("ns").to_numpy(dtype="datetime64[ns]")
    )
    return pd.Series(
        pd.to_datetime(utc_values, utc=True), index=data.index, name=time_col
    )


def engineer_title_features(
    data: pd.DataFrame,
    title_col: str = "title",
) -> pd.DataFrame:
    """Create title structure, multi-label topics, and topic argmax features."""
    if title_col not in data:
        raise KeyError(f"required title column {title_col!r} is missing")
    title = data[title_col].fillna("").astype("string").str.strip()

    prefix = np.select(
        [title.str.match(pattern, case=False) for pattern in PREFIX_PATTERNS.values()],
        list(PREFIX_PATTERNS),
        default="Other",
    )
    is_hn_who = prefix == "HN Who"

    title_tag = pd.Series("", index=data.index, dtype="object")
    for name, pattern in TAG_PATTERNS.items():
        hit = title.str.contains(pattern, case=False, regex=True)
        title_tag = title_tag.where(~hit, title_tag + "+" + name)
    title_tag = title_tag.str.lstrip("+").replace("", "none")

    body = title.str.replace(TOPIC_STRIP_REGEX, " ", case=False, regex=True)
    scores = pd.DataFrame(
        {
            topic: body.str.count(pattern, flags=re.IGNORECASE)
            for topic, pattern in TOPIC_REGEX.items()
        },
        index=data.index,
    )
    specific = scores.drop(columns=FALLBACK_TOPIC)
    main_topic = np.select(
        [specific.max(axis=1) > 0, scores[FALLBACK_TOPIC] > 0],
        [specific.idxmax(axis=1), FALLBACK_TOPIC],
        default="Other",
    )

    letter_count = title.str.count(r"[A-Za-z]")
    caps_ratio = (
        title.str.count(r"[A-Z]")
        .div(letter_count.where(letter_count.ne(0)))
        .fillna(0.0)
        .round(3)
    )
    features: dict[str, object] = {
        "prefix": prefix,
        "is_hn_who": is_hn_who,
        "title_tag": title_tag,
        "title_len": title.str.len(),
        "title_words": title.str.count(r"\S+"),
        "caps_ratio": caps_ratio,
        "is_question": title.str.endswith("?"),
        "has_number": title.str.contains(r"\d", regex=True),
        "main_topic": main_topic,
    }
    for topic, column_name in TOPIC_COLUMN_NAMES.items():
        features[f"topic_{column_name}"] = scores[topic].gt(0)
    return pd.DataFrame(features, index=data.index)


def engineer_url_features(
    data: pd.DataFrame,
    url_col: str = "url",
) -> pd.DataFrame:
    """Create URL presence, host, origin, path, year and PDF features."""
    if url_col not in data:
        raise KeyError(f"required URL column {url_col!r} is missing")
    url = data[url_col].fillna("").astype("string").str.strip()
    parts = url.str.extract(
        r"^[a-z][a-z0-9+.-]*://(?:[^/?#@]+@)?(?:www\.)?(?P<domain>[^/:?#]+)(?::\d+)?(?P<path>[^?#]*)",
        flags=re.IGNORECASE,
    )
    has_url = parts["domain"].notna()
    domain = parts["domain"].fillna("").str.lower()
    path = parts["path"].fillna("").astype("string")
    url_tld = domain.str.extract(r"\.([a-z0-9-]+)$", expand=False).fillna("none")
    stripped_path = path.str.strip("/")
    path_depth = (stripped_path.str.count("/") + 1).where(stripped_path.ne(""), 0)
    is_homepage = has_url & path_depth.eq(0)
    url_year = pd.to_numeric(
        path.str.extract(r"/((?:19|20)\d{2})(?:/|-|_|$)", expand=False),
        errors="coerce",
    ).astype("Int64")
    is_pdf = path.str.lower().str.endswith(".pdf")

    conditions = [~has_url]
    conditions.extend(
        domain.str.contains(pattern, regex=True)
        for pattern in URL_ORIGIN_REGEX.values()
    )
    conditions.append(is_homepage)
    origins = ["HN Self-Post", *URL_ORIGIN_REGEX, "Homepage"]
    url_origin = np.select(conditions, origins, default="Other Site")
    return pd.DataFrame(
        {
            "has_url": has_url,
            "url_domain": domain.where(has_url, "none"),
            "url_tld": url_tld.where(has_url, "none"),
            "url_origin": url_origin,
            "url_path_depth": path_depth.astype(int),
            "url_is_homepage": is_homepage,
            "url_year": url_year,
            "url_is_pdf": is_pdf,
        },
        index=data.index,
    )


def engineer_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return integer UTC hour and day-of-week features on the input index."""
    utc_times = _get_utc_times(data, time_col)
    return pd.DataFrame(
        {
            "hour": utc_times.dt.hour.astype("int8"),
            "dow": utc_times.dt.dayofweek.astype("int8"),
        },
        index=data.index,
    )


def engineer_cyclic_time_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
) -> pd.DataFrame:
    """Return optional cyclic UTC time features for a dummy baseline only."""
    utc_times = _get_utc_times(data, time_col)
    hour_phase = 2.0 * np.pi * utc_times.dt.hour.to_numpy(dtype=np.float64) / 24.0
    dow_phase = 2.0 * np.pi * utc_times.dt.dayofweek.to_numpy(dtype=np.float64) / 7.0
    return pd.DataFrame(
        {
            "hour_sin": np.sin(hour_phase),
            "hour_cos": np.cos(hour_phase),
            "dow_sin": np.sin(dow_phase),
            "dow_cos": np.cos(dow_phase),
        },
        index=data.index,
    )


engineer_dummy_time_features = engineer_cyclic_time_features


def _canonical_url_keys(urls: pd.Series) -> pd.Series:
    """Canonicalize full URLs while preserving paths and non-tracking queries."""
    canonical: list[object] = []
    for value in urls:
        if pd.isna(value):
            canonical.append(pd.NA)
            continue
        raw_url = str(value).strip()
        if not raw_url:
            canonical.append(pd.NA)
            continue
        try:
            parts = urlsplit(raw_url)
            hostname = parts.hostname
            port = parts.port
        except ValueError:
            canonical.append(pd.NA)
            continue
        if not parts.netloc or not hostname:
            canonical.append(pd.NA)
            continue

        scheme = parts.scheme.casefold()
        host = hostname.casefold()
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        if port is not None and not (
            (scheme == "http" and port == 80) or (scheme == "https" and port == 443)
        ):
            host = f"{host}:{port}"
        query = [
            (name, value)
            for name, value in parse_qsl(parts.query, keep_blank_values=True)
            if not name.casefold().startswith("utm_")
        ]
        canonical_scheme = "" if scheme in {"http", "https"} else scheme
        canonical.append(
            urlunsplit(
                (canonical_scheme, host, parts.path.rstrip("/"), urlencode(query), "")
            )
        )
    return pd.Series(canonical, index=urls.index, dtype="string")


def _clean_identity_keys(
    keys: pd.Series,
    sentinels: Sequence[str] = MISSING_KEY_SENTINELS,
) -> pd.Series:
    """Trim keys and treat missing, blank and placeholder values as NA."""
    values = keys.astype("string").str.strip()
    invalid = values.isna() | values.eq("")
    normalized_sentinels = {value.strip().casefold() for value in sentinels}
    if normalized_sentinels:
        invalid |= values.str.casefold().isin(normalized_sentinels)
    return values.mask(invalid, pd.NA)


def _strict_prior_counts(keys: pd.Series, times: pd.Series) -> np.ndarray:
    """Count rows sharing a key at a strictly earlier timestamp."""
    counts = np.zeros(len(times), dtype=np.int64)
    valid = keys.notna().to_numpy() & times.notna().to_numpy()
    positions = np.flatnonzero(valid)
    if positions.size == 0:
        return counts
    ordered = pd.DataFrame(
        {
            "position": positions,
            "key": keys.iloc[positions].astype("string").to_numpy(),
            "time": times.iloc[positions].array,
        }
    ).sort_values(["key", "time", "position"], kind="mergesort")
    before = ordered.groupby("key", sort=False).cumcount()
    tied = ordered.groupby(["key", "time"], sort=False).cumcount()
    counts[ordered["position"].to_numpy(dtype=np.int64)] = (before - tied).to_numpy(
        dtype=np.int64
    )
    return counts


def _strict_prior_same_day_counts(
    keys: pd.Series,
    utc_times: pd.Series,
    *,
    missing_sentinels: Sequence[str] = (),
) -> np.ndarray:
    """Count same-key posts earlier on the same UTC day, excluding ties."""
    counts = np.zeros(len(utc_times), dtype=np.int64)
    clean_keys = _clean_identity_keys(keys, missing_sentinels)
    positions = np.flatnonzero(clean_keys.notna().to_numpy())
    if positions.size == 0:
        return counts

    times = utc_times.iloc[positions]
    days = times.dt.normalize()
    groups, _ = pd.MultiIndex.from_arrays(
        [clean_keys.iloc[positions].array, days.array]
    ).factorize(sort=False)
    ordered = pd.DataFrame(
        {"position": positions, "group": groups, "time": times.array}
    ).sort_values(["group", "time", "position"], kind="mergesort")
    in_group = ordered.groupby("group", sort=False).cumcount()
    in_tie = ordered.groupby(["group", "time"], sort=False).cumcount()
    counts[ordered["position"].to_numpy(dtype=np.int64)] = (in_group - in_tie).to_numpy(
        dtype=np.int64
    )
    return counts


def engineer_queue_features(
    data: pd.DataFrame,
    time_col: str = "datetime_utc",
    domain_col: str = "url_domain",
    url_col: str = "url",
    author_col: str = "author",
    no_domain_sentinel: str = "none",
    missing_key_sentinels: Sequence[str] = MISSING_KEY_SENTINELS,
) -> pd.DataFrame:
    """Create label-free trailing-volume and strict-prior same-day counts."""
    utc_times = _get_utc_times(data, time_col)
    key_columns = (domain_col, url_col, author_col)
    missing = [column for column in key_columns if column not in data]
    if missing:
        raise KeyError(f"required queue feature columns are missing: {missing}")

    times_ns = utc_times.to_numpy(dtype="datetime64[ns]").view(np.int64)
    sorted_times_ns = np.sort(times_ns, kind="stable")
    current_positions = np.searchsorted(sorted_times_ns, times_ns, side="left")
    queue_1h = current_positions - np.searchsorted(
        sorted_times_ns, times_ns - pd.Timedelta(hours=1).value, side="left"
    )
    queue_6h = current_positions - np.searchsorted(
        sorted_times_ns, times_ns - pd.Timedelta(hours=6).value, side="left"
    )

    same_domain = _strict_prior_same_day_counts(
        data[domain_col],
        utc_times,
        missing_sentinels=(*missing_key_sentinels, no_domain_sentinel),
    )
    same_url = _strict_prior_same_day_counts(
        _canonical_url_keys(data[url_col]),
        utc_times,
        missing_sentinels=missing_key_sentinels,
    )
    same_author = _strict_prior_same_day_counts(
        data[author_col], utc_times, missing_sentinels=missing_key_sentinels
    )
    return pd.DataFrame(
        {
            "queue_1h": np.log1p(queue_1h),
            "queue_6h": np.log1p(queue_6h),
            "same_domain_today": np.log1p(same_domain),
            "same_url_today": np.log1p(same_url),
            "same_author_today": np.log1p(same_author),
        },
        index=data.index,
    )


def _history_keys(data: pd.DataFrame, key: str) -> pd.Series:
    """Return clean author, domain, or canonical full-URL history keys."""
    if key not in {"author", "url_domain", "url"}:
        raise ValueError("key must be one of 'author', 'url_domain', or 'url'")
    if key not in data:
        raise KeyError(f"required history key column {key!r} is missing")
    values = _canonical_url_keys(data[key]) if key == "url" else data[key]
    return _clean_identity_keys(values)


def _settled_outcome_features(
    data: pd.DataFrame,
    keys: pd.Series,
    times: pd.Series,
    *,
    p0: float,
    hit_threshold: int,
    settle: pd.Timedelta,
    m: float,
) -> dict[str, np.ndarray]:
    """Compute settled per-key aggregates and preserve NaN for missing keys."""
    n_rows = len(data)
    valid_queries = keys.notna().to_numpy() & times.notna().to_numpy()
    output = {
        "n": np.full(n_rows, np.nan, dtype=np.float64),
        "hit_rate": np.full(n_rows, np.nan, dtype=np.float64),
        "mean_log_points": np.full(n_rows, np.nan, dtype=np.float64),
        "ever_viral": np.full(n_rows, np.nan, dtype=np.float64),
        "best_log_points": np.full(n_rows, np.nan, dtype=np.float64),
    }
    points = pd.to_numeric(data["points"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if np.any(np.isfinite(points) & (points < 0)):
        raise ValueError("points must be non-negative when present")

    query_positions = np.flatnonzero(valid_queries)
    output["n"][query_positions] = 0.0
    output["hit_rate"][query_positions] = p0
    output["ever_viral"][query_positions] = 0.0
    source_positions = np.flatnonzero(valid_queries & np.isfinite(points))
    if source_positions.size == 0 or query_positions.size == 0:
        return output

    events = pd.DataFrame(
        {
            "key": keys.iloc[source_positions].astype("string").to_numpy(),
            "settled_at": (times.iloc[source_positions] + settle).array,
            "hit": (points[source_positions] > hit_threshold).astype(np.int64),
            "log_points": np.log1p(points[source_positions]),
        }
    )
    events = (
        events.groupby(["key", "settled_at"], as_index=False, sort=False)
        .agg(
            n=("hit", "size"),
            hits=("hit", "sum"),
            sum_log_points=("log_points", "sum"),
            best_log_points=("log_points", "max"),
        )
        .sort_values(["settled_at", "key"], kind="mergesort")
    )
    cumulative = ["n", "hits", "sum_log_points"]
    events[cumulative] = events.groupby("key", sort=False)[cumulative].cumsum()
    events["best_log_points"] = events.groupby("key", sort=False)[
        "best_log_points"
    ].cummax()

    queries = pd.DataFrame(
        {
            "position": query_positions,
            "key": keys.iloc[query_positions].astype("string").to_numpy(),
            "time": times.iloc[query_positions].array,
        }
    ).sort_values(["time", "position"], kind="mergesort")
    history = pd.merge_asof(
        queries,
        events,
        left_on="time",
        right_on="settled_at",
        by="key",
        direction="backward",
        allow_exact_matches=True,
    )

    row_positions = history["position"].to_numpy(dtype=np.int64)
    n = history["n"].fillna(0).to_numpy(dtype=np.float64)
    hits = history["hits"].fillna(0).to_numpy(dtype=np.float64)
    sums = history["sum_log_points"].to_numpy(dtype=np.float64)
    best = history["best_log_points"].to_numpy(dtype=np.float64)
    output["n"][row_positions] = n
    output["hit_rate"][row_positions] = (hits + m * p0) / (n + m)
    output["mean_log_points"][row_positions] = sums / np.where(n > 0, n, np.nan)
    output["ever_viral"][row_positions] = (hits > 0).astype(np.float64)
    output["best_log_points"][row_positions] = best
    return output


def add_history_features(
    data: pd.DataFrame,
    p0: float,
    *,
    key: Literal["author", "url_domain", "url"] = "author",
    hit_threshold: int = HIT_THRESHOLD,
    settle: str | pd.Timedelta = SETTLE_LAG,
    m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """Create label-free and settled outcome history for an entity key.

    Label-free counts use strictly earlier posts. Outcome statistics only use
    scores settled at least ``settle`` before the current post. ``p0`` must be
    the viral base rate from the chronological training split.
    """
    if key not in {"author", "url_domain", "url"}:
        raise ValueError("key must be one of 'author', 'url_domain', or 'url'")
    required = {"datetime_utc", "points", key}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not np.isfinite(m) or m <= 0:
        raise ValueError("m must be a finite number greater than zero")
    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be between 0 and 1")
    settle_delta = pd.Timedelta(settle)
    if settle_delta < SETTLE_LAG:
        raise ValueError("settle cannot be shorter than the required 3-day lag")

    keys = _history_keys(data, key)
    times = _get_utc_times(data, "datetime_utc", allow_missing=True)
    valid_mask = keys.notna().to_numpy() & times.notna().to_numpy()
    valid_positions = np.flatnonzero(valid_mask)
    output = pd.DataFrame(index=data.index)
    outcomes = _settled_outcome_features(
        data,
        keys,
        times,
        p0=float(p0),
        hit_threshold=hit_threshold,
        settle=settle_delta,
        m=float(m),
    )

    if key == "author":
        post_count = np.full(len(data), np.nan, dtype=np.float64)
        recency = np.full(len(data), np.nan, dtype=np.float64)
        days_active = np.full(len(data), np.nan, dtype=np.float64)
        is_new = np.full(len(data), np.nan, dtype=np.float64)
        if valid_positions.size:
            activity = pd.DataFrame(
                {
                    "position": valid_positions,
                    "key": keys.iloc[valid_positions].astype("string").to_numpy(),
                    "time": times.iloc[valid_positions].array,
                }
            )
            activity["day"] = activity["time"].dt.normalize()
            activity = activity.sort_values(
                ["key", "time", "position"], kind="mergesort"
            )
            earlier_posts = activity.groupby("key", sort=False).cumcount()
            same_time_posts = activity.groupby(["key", "time"], sort=False).cumcount()
            counts = (earlier_posts - same_time_posts).to_numpy(dtype=np.float64)
            row_positions = activity["position"].to_numpy(dtype=np.int64)
            post_count[row_positions] = counts
            is_new[row_positions] = (counts == 0).astype(np.float64)

            unique_times = (
                activity[["key", "time"]]
                .drop_duplicates()
                .sort_values(["key", "time"], kind="mergesort")
            )
            unique_times["recency"] = (
                unique_times.groupby("key", sort=False)["time"]
                .diff()
                .dt.total_seconds()
                .div(3600.0)
            )
            time_lookup = unique_times.set_index(["key", "time"])["recency"]
            time_keys = pd.MultiIndex.from_frame(activity[["key", "time"]])
            recency[row_positions] = time_lookup.reindex(time_keys).to_numpy(
                dtype=np.float64
            )

            unique_days = (
                activity[["key", "day"]]
                .drop_duplicates()
                .sort_values(["key", "day"], kind="mergesort")
            )
            unique_days["prior_days"] = unique_days.groupby(
                "key", sort=False
            ).cumcount()
            day_lookup = unique_days.set_index(["key", "day"])["prior_days"]
            day_keys = pd.MultiIndex.from_frame(activity[["key", "day"]])
            prior_days = day_lookup.reindex(day_keys).to_numpy(dtype=np.float64)
            days_active[row_positions] = prior_days

        output["author_post_count"] = post_count
        output["author_recency"] = recency
        output["author_days_active"] = days_active
        output["author_is_new"] = is_new
        output["author_settled_posts"] = outcomes["n"]
        output["author_hit_rate"] = outcomes["hit_rate"]
        output["author_mean_log_points"] = outcomes["mean_log_points"]
        output["author_ever_viral"] = outcomes["ever_viral"]
    elif key == "url_domain":
        counts = _strict_prior_counts(keys, times).astype(np.float64)
        counts[~valid_mask] = np.nan
        output["domain_n_posts"] = np.log1p(counts)
        output["domain_hit_rate"] = outcomes["hit_rate"]
    else:
        counts = _strict_prior_counts(keys, times).astype(np.float64)
        counts[~valid_mask] = np.nan
        output["url_n_prior_posts"] = counts
        hours_since_first = np.full(len(data), np.nan, dtype=np.float64)
        if valid_positions.size:
            urls = pd.DataFrame(
                {
                    "position": valid_positions,
                    "key": keys.iloc[valid_positions].astype("string").to_numpy(),
                    "time": times.iloc[valid_positions].array,
                }
            )
            first_by_key = urls.groupby("key", sort=False)["time"].min()
            first_times = urls["key"].map(first_by_key)
            elapsed = (urls["time"] - first_times).dt.total_seconds().div(3600.0)
            elapsed = elapsed.where(elapsed.gt(0))
            hours_since_first[urls["position"].to_numpy(dtype=np.int64)] = (
                elapsed.to_numpy(dtype=np.float64)
            )
        output["hours_since_url_first_posted"] = hours_since_first
        output["url_best_prior_points"] = outcomes["best_log_points"]
    return output


def add_author_history_features(
    data: pd.DataFrame,
    p0: float,
    hit_threshold: int = HIT_THRESHOLD,
    settle: str | pd.Timedelta = SETTLE_LAG,
    m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """Create author-history features using the shared history implementation."""
    return add_history_features(
        data,
        p0=p0,
        key="author",
        hit_threshold=hit_threshold,
        settle=settle,
        m=m,
    )


def assert_no_leak(frame: pd.DataFrame) -> None:
    """Reject targets, raw outcomes, and columns outside the feature allowlist."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    leaked = sorted(set(frame.columns) & LEAKAGE_COLUMNS)
    if leaked:
        raise ValueError(f"leakage columns are not allowed in model features: {leaked}")
    unapproved = sorted(set(frame.columns) - ALLOWED_FEATURE_COLUMNS)
    if unapproved:
        raise ValueError(f"unapproved model feature columns: {unapproved}")


def model_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Select approved model columns and enforce the no-leak contract."""
    assert_no_leak(features)
    missing = [column for column in MODEL_FEATURE_COLUMNS if column not in features]
    if missing:
        raise ValueError(f"Missing model feature columns: {missing}")
    frame = features.loc[:, MODEL_FEATURE_COLUMNS].copy()
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype("float32")
    assert_no_leak(frame)
    return frame


def make_preprocessor(
    model: Literal["logistic", "lightgbm"],
    *,
    category_min_frequency: int = 100,
) -> ColumnTransformer:
    """Build train-fitted preprocessing for LogisticRegression or LightGBM."""
    if model not in {"logistic", "lightgbm"}:
        raise ValueError("model must be 'logistic' or 'lightgbm'")
    if category_min_frequency < 1:
        raise ValueError("category_min_frequency must be a positive integer")

    numeric_transformer = (
        StandardScaler() if model == "logistic" else FunctionTransformer(csr_matrix)
    )
    time_transformer = (
        OneHotEncoder(categories=TIME_CATEGORIES, handle_unknown="ignore")
        if model == "logistic"
        else FunctionTransformer(csr_matrix)
    )
    text_min_df = 5 if model == "logistic" else 20
    text_max_features = None if model == "logistic" else 5000
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("time", time_transformer, TIME_FEATURES),
            (
                "categorical",
                OneHotEncoder(
                    min_frequency=category_min_frequency,
                    handle_unknown="infrequent_if_exist",
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=text_min_df,
                    max_features=text_max_features,
                    sublinear_tf=True,
                ),
                TEXT_FEATURE,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def _embedding_cache_paths(cache_path: str | Path) -> tuple[Path, Path, Path]:
    """Return embedding-array, ID-order, and model-manifest paths."""
    path = Path(cache_path)
    if path.suffix != ".npy":
        raise ValueError("cache_path must end with .npy")
    return (
        path,
        path.with_name(f"{path.stem}.ids.npy"),
        path.with_name(f"{path.stem}.meta.json"),
    )


def _encode_titles(
    titles: Sequence[str],
    *,
    encoder: object | None,
    batch_size: int,
) -> np.ndarray:
    """Encode and L2-normalize title strings with MiniLM."""
    if encoder is None:
        encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    encode = getattr(encoder, "encode", None)
    if encode is None:
        raise TypeError("encoder must provide an encode() method")
    vectors = np.asarray(
        encode(
            list(titles),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    expected_shape = (len(titles), EMBEDDING_DIMENSION)
    if vectors.shape != expected_shape:
        raise ValueError(
            f"encoder returned shape {vectors.shape}; expected {expected_shape}"
        )
    if not np.isfinite(vectors).all():
        raise ValueError("encoder returned non-finite embeddings")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms > 0)
    return vectors


def title_embeddings_by_id(
    data: pd.DataFrame,
    cache_path: str | Path,
    *,
    ids: Sequence[object] | pd.Series | None = None,
    encoder: object | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Load or create normalized MiniLM vectors and return them in requested ID order.

    Vectors are stored in ``.npy`` and the corresponding ID order in a sibling
    ``.ids.npy`` file. New IDs are encoded and appended; lookup is always by ID,
    never by assuming that the requested row shares a cached position.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    missing = {"id", "title"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing embedding input columns: {sorted(missing)}")
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if data["id"].isna().any():
        raise ValueError("id cannot contain missing values")
    data_ids = data["id"].map(str)
    if data_ids.duplicated().any():
        raise ValueError("id values must be unique in embedding input data")

    requested_ids: list[str]
    if ids is None:
        requested_ids = [str(value) for value in data_ids.tolist()]
    else:
        requested_values = list(ids)
        if pd.Series(requested_values, dtype="object").isna().any():
            raise ValueError("requested IDs cannot contain missing values")
        requested_ids = [str(value) for value in requested_values]
    title_values = [
        str(value) for value in data["title"].fillna("").astype("string").tolist()
    ]
    title_by_id: dict[str, str] = dict(zip(data_ids.tolist(), title_values))
    missing_input_ids = sorted(set(requested_ids) - title_by_id.keys())
    if missing_input_ids:
        raise KeyError(
            f"requested IDs are absent from embedding input data: {missing_input_ids[:5]}"
        )

    vector_path, ids_path, metadata_path = _embedding_cache_paths(cache_path)
    cache_states = (vector_path.exists(), ids_path.exists(), metadata_path.exists())
    if any(cache_states) and not all(cache_states):
        raise ValueError(
            "embedding cache is incomplete; remove its files and rebuild it"
        )

    if all(cache_states):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("model") != EMBEDDING_MODEL_NAME:
            raise ValueError("embedding cache was created with a different model")
        cached_ids = np.load(ids_path, allow_pickle=False).astype(str)
        cached_vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        if cached_vectors.shape != (len(cached_ids), EMBEDDING_DIMENSION):
            raise ValueError("embedding cache dimensions do not match its ID order")
        if len(set(cached_ids.tolist())) != len(cached_ids):
            raise ValueError("embedding cache contains duplicate IDs")
        cached_positions = {story_id: pos for pos, story_id in enumerate(cached_ids)}
    else:
        cached_ids = np.asarray([], dtype=str)
        cached_vectors = np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        cached_positions: dict[str, int] = {}

    new_ids = [
        story_id
        for story_id in dict.fromkeys(requested_ids)
        if story_id not in cached_positions
    ]
    if new_ids:
        new_titles = [str(title_by_id[story_id]) for story_id in new_ids]
        new_vectors = _encode_titles(
            new_titles,
            encoder=encoder,
            batch_size=batch_size,
        )
        updated_ids = np.concatenate([cached_ids, np.asarray(new_ids, dtype=str)])
        updated_vectors = np.vstack(
            [np.asarray(cached_vectors, dtype=np.float32), new_vectors]
        )
        vector_path.parent.mkdir(parents=True, exist_ok=True)
        vector_tmp = vector_path.with_name(f".{vector_path.name}.tmp")
        ids_tmp = ids_path.with_name(f".{ids_path.name}.tmp")
        metadata_tmp = metadata_path.with_name(f".{metadata_path.name}.tmp")
        with vector_tmp.open("wb") as stream:
            np.save(stream, updated_vectors, allow_pickle=False)
        with ids_tmp.open("wb") as stream:
            np.save(stream, updated_ids, allow_pickle=False)
        metadata_tmp.write_text(
            json.dumps(
                {"model": EMBEDDING_MODEL_NAME, "dimension": EMBEDDING_DIMENSION}
            ),
            encoding="utf-8",
        )
        os.replace(vector_tmp, vector_path)
        os.replace(ids_tmp, ids_path)
        os.replace(metadata_tmp, metadata_path)
        cached_ids = updated_ids
        cached_vectors = updated_vectors
        cached_positions = {story_id: pos for pos, story_id in enumerate(cached_ids)}

    selected_positions = np.asarray(
        [cached_positions[story_id] for story_id in requested_ids], dtype=np.int64
    )
    return np.asarray(cached_vectors[selected_positions], dtype=np.float32)


def append_title_embeddings(
    matrix: Any,
    data: pd.DataFrame,
    row_ids: Sequence[object] | pd.Series,
    cache_path: str | Path,
    *,
    encoder: object | None = None,
    batch_size: int = 256,
) -> csr_matrix:
    """Append ID-aligned cached MiniLM vectors to a sparse model matrix."""
    if getattr(matrix, "shape", None) is None or len(matrix.shape) != 2:
        raise TypeError("matrix must be a 2D dense or sparse matrix")
    if matrix.shape[0] != len(row_ids):
        raise ValueError("row_ids must contain one ID for each matrix row")
    vectors = title_embeddings_by_id(
        data,
        cache_path,
        ids=row_ids,
        encoder=encoder,
        batch_size=batch_size,
    )
    base = matrix.tocsr() if issparse(matrix) else csr_matrix(matrix)
    return csr_matrix(
        hstack((base, csr_matrix(vectors)), format="csr", dtype=np.float32)
    )


def build_features(
    raw: pd.DataFrame,
    p0: float,
    *,
    hit_threshold: int = HIT_THRESHOLD,
    settle: str | pd.Timedelta = SETTLE_LAG,
    smoothing_m: float = SMOOTHING_M,
) -> pd.DataFrame:
    """Build all Phase 1 features directly from raw Algolia story rows.

    ``p0`` must be the viral base rate from the chronological training split.
    Raw outcomes are used internally only to calculate settled history and are
    omitted from the returned feature-only DataFrame. The caller's input is
    not mutated; output rows preserve its original order and index.
    """
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("raw must be a pandas DataFrame")
    required = {"id", "title", "url", "points", "author", "created_at_i"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required raw columns: {sorted(missing)}")
    if raw["id"].isna().any() or raw["id"].map(str).duplicated().any():
        raise ValueError("id values must be present and unique")
    if not np.isfinite(p0) or not 0 <= p0 <= 1:
        raise ValueError("p0 must be the finite training base rate in [0, 1]")
    settle_delta = pd.Timedelta(settle)
    if settle_delta < SETTLE_LAG:
        raise ValueError("settle cannot be shorter than the required 3-day lag")
    if not np.isfinite(smoothing_m) or smoothing_m <= 0:
        raise ValueError("smoothing_m must be finite and greater than zero")

    original_index = raw.index.copy()
    working = raw.copy().reset_index(drop=True)
    working["datetime_utc"] = pd.to_datetime(
        working["created_at_i"], unit="s", utc=True, errors="coerce"
    )
    if working["datetime_utc"].isna().any():
        raise ValueError("created_at_i must contain valid Unix timestamps")
    working["_stable_id"] = working["id"].map(str)
    working = working.sort_values(["datetime_utc", "_stable_id"], kind="mergesort")

    title_features = engineer_title_features(working)
    url_features = engineer_url_features(working)
    canonical = working.join(url_features)
    features = pd.DataFrame(index=working.index)
    features["title"] = working["title"].fillna("").astype(str)
    features = features.join(title_features).join(url_features)
    features = features.join(engineer_time_features(canonical))
    features = features.join(engineer_queue_features(canonical))
    for key in ("author", "url_domain", "url"):
        history = add_history_features(
            canonical,
            p0=p0,
            key=key,
            hit_threshold=hit_threshold,
            settle=settle_delta,
            m=smoothing_m,
        )
        features = features.join(history)
    features["domain"] = features["url_domain"]

    if len(features) != len(raw) or not features.index.equals(working.index):
        raise RuntimeError("feature joins changed the input row alignment")
    features = features.reindex(pd.RangeIndex(len(raw)))
    features.index = original_index
    return features
