"""Keyword tables and the regexes derived from them for title and URL features."""

import re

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

# FALLBACK_TOPIC = "Apps/Tools"
# # Topic order decides main_topic ties (first topic wins).
# # fmt: off
# TOPIC_KEYWORDS: dict[str, list[str]] = {
#     "Obituary": [
#         "dies", "died", "has died", "passed away", "dead at", "obituary", "in memoriam",
#         "r.i.p",
#     ],
#     "AI/ML": [
#         "ai", "a.i", "llm", "llms", "gpt", "gpt-4", "gpt-5", "chatgpt", "openai",
#         "anthropic", "claude", "gemini", "llama", "mistral", "deepseek", "copilot",
#         "mcp", "agentic", "machine learning", "deep learning", "neural",
#         "neural network", "transformer", "transformers", "diffusion",
#         "artificial intelligence", "ai model", "ai models", "language model",
#         "language models", "ai agent", "ai agents", "coding agent", "coding agents",
#         "prompt engineering", "prompt injection", "system prompt", "inference", "rag",
#         "chatbot", "embeddings", "fine-tuning", "stable diffusion", "midjourney",
#         "robot", "robots", "robotics", "vibe coding",
#     ],
#     "Crypto": [
#         "bitcoin", "crypto", "cryptocurrency", "blockchain", "ethereum", "nft", "nfts",
#         "web3", "stablecoin", "coinbase", "ftx", "solana",
#     ],
#     "Security": [
#         "security", "vulnerability", "vulnerabilities", "exploit", "hack", "hacked",
#         "hackers", "breach", "malware", "ransomware", "encryption", "encrypted",
#         "privacy", "cve", "phishing", "password", "passwords", "surveillance", "leak",
#         "leaked", "attack", "attacks", "backdoor", "spyware", "zero-day", "tracking",
#         "secure", "cyber", "cybersecurity",
#     ],
#     "Programming": [
#         "python", "rust", "javascript", "typescript", "java", "golang", "haskell",
#         "lisp", "zig", "kotlin", "swift", "ruby", "rails", "php", "elixir", "erlang",
#         "ocaml", "scala", "clojure", "compiler", "programming", "programmer",
#         "programmers", "code", "coding", "api", "apis", "library", "framework",
#         "algorithm", "algorithms", "debugging", "debugger", "refactor", "refactoring",
#         "functional", "programming language", "type system", "type checker", "syntax",
#         "developer", "developers", "dev", "software engineering", "unit tests",
#         "memory leak", "memory safety", "parser", "interpreter", "runtime", "sdk",
#         "regex",
#     ],
#     "Dev Tools": [
#         "git", "github", "gitlab", "terminal", "cli", "editor", "vim", "neovim",
#         "emacs", "vscode", "vs code", "ide", "markdown", "shell", "bash", "zsh",
#         "command line", "command-line", "npm", "package manager", "linter", "devtools",
#     ],
#     "Web": [
#         "web", "browser", "browsers", "css", "html", "react", "frontend", "website",
#         "websites", "chrome", "firefox", "safari", "http", "wasm", "webassembly",
#         "node", "nodejs", "url", "dns", "internet", "search engine", "seo",
#         "cloudflare", "cdn",
#     ],
#     "Infra/DevOps": [
#         "linux", "kubernetes", "k8s", "docker", "aws", "cloud", "server", "servers",
#         "serverless", "database", "databases", "postgres", "postgresql", "sqlite",
#         "sql", "mysql", "redis", "devops", "outage", "unix", "kernel", "infrastructure",
#         "storage", "network", "networking", "protocol", "distributed", "backup",
#         "self-hosted", "self-hosting", "datacenter", "data center", "scale", "scaling",
#         "latency",
#     ],
#     "Data": [
#         "data", "dataset", "datasets", "analytics", "analysis", "visualization",
#         "statistics", "pandas", "spreadsheet", "excel", "dashboard", "etl", "big data",
#     ],
#     "OS/Platforms": [
#         "windows", "macos", "mac", "ios", "android", "iphone", "ipad", "apple watch",
#         "operating system", "desktop", "mobile", "app store", "play store",
#         "smartphone", "phone", "phones",
#     ],
#     "Hardware": [
#         "hardware", "chip", "chips", "cpu", "cpus", "gpu", "gpus", "arm", "risc-v",
#         "semiconductor", "semiconductors", "raspberry pi", "arduino", "fpga", "battery",
#         "batteries", "laptop", "laptops", "tsmc", "intel", "amd", "processor",
#         "keyboard", "usb", "ssd", "electronics", "3d printing", "3d printer", "display",
#         "screen", "sensor", "device", "devices",
#     ],
#     "Open Source": [
#         "open source", "open-source", "oss", "foss", "license", "licensing", "gpl",
#         "mit license", "open-sourced", "open-sourcing", "self-host",
#     ],
#     "Startups": [
#         "startup", "startups", "founder", "founders", "vc", "vcs", "funding", "raises",
#         "raised", "yc", "y combinator", "ipo", "acquisition", "acquires", "acquired",
#         "saas", "revenue", "valuation", "investors", "seed", "series a", "bootstrapped",
#         "mrr", "customers",
#     ],
#     "Big Tech": [
#         "google", "apple", "microsoft", "amazon", "meta", "facebook", "tesla", "nvidia",
#         "twitter", "netflix", "uber", "layoffs", "ceo", "antitrust", "musk", "elon",
#         "zuckerberg", "bezos", "instagram", "whatsapp", "tiktok", "x.com", "samsung",
#         "ibm", "oracle", "spacex", "bytedance", "alphabet",
#     ],
#     "Space": [
#         "space", "nasa", "rocket", "rockets", "mars", "moon", "lunar", "satellite",
#         "satellites", "starship", "orbit", "telescope", "astronomy", "astronaut",
#         "astronauts", "esa", "jwst", "asteroid", "galaxy", "universe", "black hole",
#         "starlink",
#     ],
#     "Science": [
#         "science", "scientist", "scientists", "research", "researchers", "study",
#         "studies", "physics", "biology", "chemistry", "quantum", "brain", "dna", "gene",
#         "genes", "genetic", "math", "mathematics", "mathematician", "theory", "theorem",
#         "evolution", "species", "fossil", "cells", "molecule", "particle", "experiment",
#         "discovered", "discovery", "archaeologists", "ancient", "ocean", "animals",
#         "bacteria",
#     ],
#     "Health/Medicine": [
#         "health", "medical", "medicine", "cancer", "disease", "diseases", "drug",
#         "drugs", "fda", "vaccine", "vaccines", "covid", "covid-19", "coronavirus",
#         "virus", "pandemic", "patients", "hospital", "doctors", "diet", "food",
#         "obesity", "alzheimer", "alzheimer's", "mental health", "depression",
#         "exercise", "heart disease", "heart attack", "treatment", "therapy", "aging",
#         "longevity", "nutrition", "ozempic", "sleep apnea", "sleep deprivation",
#     ],
#     "Energy/Climate": [
#         "energy", "solar", "nuclear", "oil", "natural gas", "electric", "electricity",
#         "ev", "evs", "battery storage", "climate", "climate change", "carbon",
#         "emissions", "renewable", "renewables", "wind power", "power grid", "fusion",
#         "coal", "heat pump", "heat pumps", "heatwave", "drinking water",
#         "global warming", "hydrogen", "environment", "pollution",
#     ],
#     "Transport": [
#         "car", "cars", "self-driving", "autonomous", "waymo", "vehicle", "vehicles",
#         "flight", "flights", "airline", "airlines", "boeing", "airbus", "plane",
#         "planes", "aircraft", "drone", "drones", "train", "trains", "rail", "bike",
#         "bikes", "traffic", "transit",
#     ],
#     "Politics/World": [
#         "government", "congress", "senate", "election", "elections", "trump", "biden",
#         "obama", "president", "white house", "china", "chinese", "russia", "russian",
#         "ukraine", "iran", "israel", "india", "eu", "europe", "european", "uk", "u.s",
#         "usa", "america", "american", "americans", "war", "military", "pentagon",
#         "democracy", "police", "immigration", "nato", "germany", "japan", "canada",
#         "france", "california", "taiwan", "fbi", "nsa", "cia", "doge",
#     ],
#     "Law/Regulation": [
#         "law", "laws", "court", "courts", "lawsuit", "sues", "sued", "judge",
#         "regulation", "regulations", "regulators", "policy", "ban", "bans", "banned",
#         "patent", "patents", "copyright", "gdpr", "ftc", "doj", "supreme court",
#         "legal", "illegal", "rights", "censorship",
#     ],
#     "Economy/Finance": [
#         "economy", "economic", "economics", "market", "markets", "stock", "stocks",
#         "inflation", "tax", "taxes", "tariff", "tariffs", "money", "price", "prices",
#         "pricing", "cost", "costs", "bank", "banks", "banking", "finance", "financial",
#         "interest rates", "recession", "debt", "billion", "million", "trade",
#         "payments", "housing", "rent", "wealth", "income", "investing", "stripe",
#         "fintech",
#     ],
#     "Career/Work": [
#         "job", "jobs", "career", "careers", "hiring", "interview", "interviews",
#         "remote", "salary", "salaries", "manager", "managers", "management",
#         "engineers", "engineer", "productivity", "work", "working", "workers",
#         "employees", "office", "team", "teams", "resume", "freelance", "burnout",
#         "hire", "fired", "leadership", "meetings",
#     ],
#     "Media/Culture": [
#         "music", "art", "artist", "artists", "book", "books", "film", "films", "movie",
#         "movies", "youtube", "podcast", "spotify", "tv", "television", "news",
#         "journalism", "media", "social media", "reddit", "wikipedia", "novel",
#         "writing", "writer", "reading", "blog", "blogging", "photography", "photo",
#         "photos", "video", "videos", "audio", "radio", "culture", "history",
#         "historical", "museum", "magazine", "newsletter", "comics", "anime", "poetry",
#         "fiction", "sci-fi", "mastodon", "bluesky", "substack",
#     ],
#     "Education": [
#         "education", "school", "schools", "students", "student", "university",
#         "universities", "college", "teaching", "teachers", "learn", "learning",
#         "course", "courses", "tutorial", "guide", "kids", "children", "phd", "stanford",
#         "harvard", "explained", "introduction", "beginners",
#     ],
#     "Design/UX": [
#         "design", "designer", "designers", "ux", "ui", "font", "fonts", "typography",
#         "figma", "interface", "color", "colors", "icons", "usability", "accessibility",
#         "visual", "interactive", "animation",
#     ],
#     "Gaming": [
#         "game", "games", "gaming", "nintendo", "steam", "playstation", "xbox", "chess",
#         "puzzle", "minecraft", "doom", "retro", "emulator", "gamedev", "game engine",
#         "multiplayer",
#     ],
#     "Apps/Tools": [
#         "app", "apps", "tool", "tools", "software", "platform", "extension", "plugin",
#         "plugins", "generator", "tracker", "converter", "calculator", "alternative",
#         "built", "build", "building", "launch", "launches", "released", "release",
#         "version", "beta", "service", "product", "notes", "email", "calendar", "chat",
#         "automation", "workflow", "template", "templates", "bot", "utility", "system",
#         "systems",
#     ],
# }
# URL_ORIGIN: dict[str, list[str]] = {
#     "App Store": [
#         "apps.apple.com", "play.google.com", "chromewebstore.google.com",
#         "addons.mozilla.org", "marketplace.visualstudio.com", "producthunt.com",
#     ],
#     "Package Registry": [
#         "npmjs.com", "pypi.org", "crates.io", "pkg.go.dev", "rubygems.org",
#         "hub.docker.com", "packagist.org", "nuget.org",
#     ],
#     "Code Repo": [
#         "github.com", "gitlab.com", "codeberg.org", "sr.ht", "bitbucket.org",
#         "sourceforge.net", "gitee.com",
#     ],
#     "AI Hub": [
#         "huggingface.co", "replicate.com", "kaggle.com", "paperswithcode.com",
#     ],
#     "Academic": [
#         "arxiv.org", "doi.org", "acm.org", "ieee.org", "nature.com", "science.org",
#         "sciencedirect.com", "springer.com", "researchgate.net", "biorxiv.org",
#         "medrxiv.org", "ncbi.nlm.nih.gov", "pnas.org", "cell.com", "thelancet.com",
#         "nejm.org", "plos.org", "openreview.net", "semanticscholar.org", "ssrn.com",
#         "edu", "edu.*", "ac.*",
#     ],
#     "Video": [
#         "youtube.com", "youtu.be", "vimeo.com", "twitch.tv", "tiktok.com",
#         "dailymotion.com",
#     ],
#     "Social/Forum": [
#         "twitter.com", "x.com", "reddit.com", "news.ycombinator.com", "bsky.app",
#         "mastodon.social", "lemmy.ml", "lemmy.world", "linkedin.com", "threads.net",
#         "facebook.com", "instagram.com", "lobste.rs", "stackoverflow.com",
#         "stackexchange.com", "quora.com", "discord.com", "discourse.org", "tildes.net",
#     ],
#     "Static Hosting": [
#         "github.io", "gitlab.io", "pages.dev", "netlify.app", "vercel.app",
#         "notion.site", "fly.dev", "onrender.com", "herokuapp.com", "replit.app",
#         "surge.sh", "glitch.me",
#     ],
#     "Blog Platform": [
#         "medium.com", "substack.com", "dev.to", "hashnode.dev", "wordpress.com",
#         "blogspot.com", "ghost.io", "bearblog.com", "write.as", "tumblr.com",
#         "posthaven.com", "micro.blog",
#     ],
#     "Wiki/Docs": [
#         "wikipedia.org", "wikimedia.org", "docs.google.com", "readthedocs.io",
#         "readthedocs.org", "gitbook.io", "developer.mozilla.org", "archive.org",
#         "archive.ph", "archive.is",
#     ],
#     "Big Tech": [
#         "blog.google", "googleblog.com", "research.google", "apple.com",
#         "microsoft.com", "engineering.fb.com", "ai.meta.com", "aws.amazon.com",
#         "openai.com", "anthropic.com", "deepmind.google", "blog.cloudflare.com",
#         "netflixtechblog.com", "nvidia.com",
#     ],
#     "News/Magazine": [
#         "nytimes.com", "theguardian.com", "bbc.com", "bbc.co.uk", "reuters.com",
#         "bloomberg.com", "wsj.com", "washingtonpost.com", "cnn.com", "cnbc.com",
#         "apnews.com", "npr.org", "ft.com", "economist.com", "theatlantic.com",
#         "newyorker.com", "axios.com", "politico.com", "theverge.com", "arstechnica.com",
#         "techcrunch.com", "wired.com", "theregister.com", "404media.co", "engadget.com",
#         "zdnet.com", "businessinsider.com", "forbes.com", "fortune.com", "vice.com",
#         "vox.com", "qz.com", "theinformation.com", "semafor.com", "scitechdaily.com",
#         "phys.org", "sciencedaily.com", "newscientist.com", "quantamagazine.org",
#         "scientificamerican.com", "nautil.us", "aeon.co", "technologyreview.com",
#         "hackster.io", "cnx-software.com", "tomshardware.com", "anandtech.com",
#         "phoronix.com", "lwn.net", "venturebeat.com", "thenextweb.com",
#         "restofworld.org", "propublica.org", "latimes.com", "nbcnews.com",
#         "cbsnews.com", "abcnews.go.com", "aljazeera.com", "dw.com", "spiegel.de",
#         "lemonde.fr", "japantimes.co.jp", "scmp.com", "theconversation.com",
#         "bleepingcomputer.com", "krebsonsecurity.com", "theintercept.com", "slate.com",
#         "time.com", "usatoday.com", "independent.co.uk", "telegraph.co.uk",
#     ],
#     "Government": [
#         "gov", "gov.*", "gob.*", "gouv.fr", "bund.de", "europa.eu", "mil", "gc.ca",
#     ],
# }
# # fmt: on

# # Longest keyword first so that "neural network" is not shadowed by "neural".
# TOPIC_REGEX = {
#     topic: r"\b(?:"
#     + "|".join(re.escape(word) for word in sorted(words, key=len, reverse=True))
#     + r")\b"
#     for topic, words in TOPIC_KEYWORDS.items()
# }
# TOPIC_COLUMN_NAMES = {
#     topic: re.sub(r"[^a-z0-9]+", "_", topic.casefold()).strip("_")
#     for topic in TOPIC_KEYWORDS
# }
# TOPIC_STRIP_REGEX = (
#     r"^(?:"
#     + "|".join(pattern for name, pattern in PREFIX_PATTERNS.items() if name != "HN Who")
#     + r")\s*:?\s*|"
#     + "|".join(TAG_PATTERNS.values())
# )
# # "*" in a URL_ORIGIN domain stands for a two-letter country code.
# URL_ORIGIN_REGEX = {
#     origin: r"(?:^|\.)(?:"
#     + "|".join(re.escape(domain).replace(r"\*", "[a-z]{2}") for domain in domains)
#     + r")$"
#     for origin, domains in URL_ORIGIN.items()
# }
