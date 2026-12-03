"""Regex patterns for title prefixes and tags."""

# Prefix order matters: HN Who has to be recognized before Ask HN.
PREFIX_PATTERNS: dict[str, str] = {
    "HN Who": r"ask hn\s*:?\s*(?:who is hiring|who wants to be hired|freelancer\?\s*seeking freelancer)",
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
