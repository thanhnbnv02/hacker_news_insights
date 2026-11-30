"""Feature engineering for Hacker News titles and URLs.

Usage:
    import pandas as pd
    from title_url_preproc import engineer_title_features, engineer_url_features

    new_df = pd.read_json("raw_data/hacker_news_data.json")
    df = engineer_title_features(new_df).join(engineer_url_features(new_df))
"""

import re

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Title features
# ---------------------------------------------------------------------------

# First match wins, so 'HN Who' must come before 'Ask HN' (its titles start with "Ask HN:").
PREFIX_PATTERNS = {
    # Monthly threads: "Ask HN: Who is hiring? (Dec 2026)", "Ask HN: Who wants to be hired? (...)",
    # "Ask HN: Freelancer? Seeker of freelancer? (...)"
    'HN Who':    r'ask hn\s*:?\s*(?:who is hiring|who wants to be hired|freelancer\?\s*seeker of freelancer)',
    'Show HN':   r'show hn\b',
    'Ask HN':    r'ask hn\b',
    'Tell HN':   r'tell hn\b',
    'Launch HN': r'launch hn\b',
}

TAG_PATTERNS = {
    'year':  r'\((?:19|20)\d{2}\)',
    'video': r'\[video\]',
    'pdf':   r'\[pdf\]',
}

# Keyword lists per topic. Title gets the topic with the most keyword hits;
# ties go to the topic listed first (so specific topics come before generic ones);
# no hits -> 'Other'.
TOPIC_KEYWORDS = {
    # Listed first so "X, creator of Python, has died" goes here and not to Programming.
    'Obituary':       ['dies', 'died', 'has died', 'passed away', 'dead at', 'obituary', 'in memoriam',
                       'r.i.p'],
    # Only specific AI terms: single words like 'model', 'agent', 'intelligence', 'prompt'
    # also mean business model, real estate agent, CIA intelligence, ... so only phrases are used.
    'AI/ML':          ['ai', 'a.i', 'llm', 'llms', 'gpt', 'gpt-4', 'gpt-5', 'chatgpt', 'openai', 'anthropic',
                       'claude', 'gemini', 'llama', 'mistral', 'deepseek', 'copilot', 'mcp', 'agentic',
                       'machine learning', 'deep learning', 'neural', 'neural network', 'transformer',
                       'transformers', 'diffusion', 'artificial intelligence', 'ai model', 'ai models',
                       'language model', 'language models', 'ai agent', 'ai agents', 'coding agent',
                       'coding agents', 'prompt engineering', 'prompt injection', 'system prompt',
                       'inference', 'rag', 'chatbot', 'embeddings', 'fine-tuning',
                       'stable diffusion', 'midjourney', 'robot', 'robots', 'robotics', 'vibe coding'],
    'Crypto':         ['bitcoin', 'crypto', 'cryptocurrency', 'blockchain', 'ethereum', 'nft', 'nfts', 'web3',
                       'stablecoin', 'coinbase', 'ftx', 'solana'],
    'Security':       ['security', 'vulnerability', 'vulnerabilities', 'exploit', 'hack', 'hacked', 'hackers',
                       'breach', 'malware', 'ransomware', 'encryption', 'encrypted', 'privacy', 'cve', 'phishing',
                       'password', 'passwords', 'surveillance', 'leak', 'leaked', 'attack', 'attacks',
                       'backdoor', 'spyware', 'zero-day', 'tracking', 'secure', 'cyber', 'cybersecurity'],
    'Programming':    ['python', 'rust', 'javascript', 'typescript', 'java', 'golang', 'haskell', 'lisp', 'zig',
                       'kotlin', 'swift', 'ruby', 'rails', 'php', 'elixir', 'erlang', 'ocaml', 'scala', 'clojure',
                       'compiler', 'programming', 'programmer', 'programmers', 'code', 'coding', 'api', 'apis',
                       'library', 'framework', 'algorithm', 'algorithms', 'debugging', 'debugger', 'refactor',
                       'refactoring', 'functional', 'programming language', 'type system', 'type checker',
                       'syntax', 'developer', 'developers', 'dev', 'software engineering', 'unit tests',
                       'memory leak', 'memory safety', 'parser', 'interpreter', 'runtime', 'sdk', 'regex'],
    'Dev Tools':      ['git', 'github', 'gitlab', 'terminal', 'cli', 'editor', 'vim', 'neovim', 'emacs', 'vscode',
                       'vs code', 'ide', 'markdown', 'shell', 'bash', 'zsh', 'command line', 'command-line',
                       'npm', 'package manager', 'linter', 'devtools'],
    'Web':            ['web', 'browser', 'browsers', 'css', 'html', 'react', 'frontend', 'website', 'websites',
                       'chrome', 'firefox', 'safari', 'http', 'wasm', 'webassembly', 'node', 'nodejs',
                       'url', 'dns', 'internet', 'search engine', 'seo', 'cloudflare', 'cdn'],
    'Infra/DevOps':   ['linux', 'kubernetes', 'k8s', 'docker', 'aws', 'cloud', 'server', 'servers', 'serverless',
                       'database', 'databases', 'postgres', 'postgresql', 'sqlite', 'sql', 'mysql', 'redis',
                       'devops', 'outage', 'unix', 'kernel', 'infrastructure', 'storage', 'network',
                       'networking', 'protocol', 'distributed', 'backup', 'self-hosted', 'self-hosting',
                       'datacenter', 'data center', 'scale', 'scaling', 'latency'],
    'Data':           ['data', 'dataset', 'datasets', 'analytics', 'analysis', 'visualization', 'statistics',
                       'pandas', 'spreadsheet', 'excel', 'dashboard', 'etl', 'big data'],
    'OS/Platforms':   ['windows', 'macos', 'mac', 'ios', 'android', 'iphone', 'ipad', 'apple watch',
                       'operating system', 'desktop', 'mobile', 'app store', 'play store', 'smartphone',
                       'phone', 'phones'],
    'Hardware':       ['hardware', 'chip', 'chips', 'cpu', 'cpus', 'gpu', 'gpus', 'arm', 'risc-v', 'semiconductor',
                       'semiconductors', 'raspberry pi', 'arduino', 'fpga', 'battery', 'batteries', 'laptop',
                       'laptops', 'tsmc', 'intel', 'amd', 'processor', 'keyboard', 'usb', 'ssd', 'electronics',
                       '3d printing', '3d printer', 'display', 'screen', 'sensor', 'device', 'devices'],
    'Open Source':    ['open source', 'open-source', 'oss', 'foss', 'license', 'licensing', 'gpl', 'mit license',
                       'open-sourced', 'open-sourcing', 'self-host'],
    'Startups':       ['startup', 'startups', 'founder', 'founders', 'vc', 'vcs', 'funding', 'raises', 'raised',
                       'yc', 'y combinator', 'ipo', 'acquisition', 'acquires', 'acquired', 'saas', 'revenue',
                       'valuation', 'investors', 'seed', 'series a', 'bootstrapped', 'mrr', 'customers'],
    'Big Tech':       ['google', 'apple', 'microsoft', 'amazon', 'meta', 'facebook', 'tesla', 'nvidia',
                       'twitter', 'netflix', 'uber', 'layoffs', 'ceo', 'antitrust', 'musk', 'elon', 'zuckerberg',
                       'bezos', 'instagram', 'whatsapp', 'tiktok', 'x.com', 'samsung', 'ibm', 'oracle',
                       'spacex', 'bytedance', 'alphabet'],
    'Space':          ['space', 'nasa', 'rocket', 'rockets', 'mars', 'moon', 'lunar', 'satellite', 'satellites',
                       'starship', 'orbit', 'telescope', 'astronomy', 'astronaut', 'astronauts', 'esa', 'jwst',
                       'asteroid', 'galaxy', 'universe', 'black hole', 'starlink'],
    'Science':        ['science', 'scientist', 'scientists', 'research', 'researchers', 'study', 'studies',
                       'physics', 'biology', 'chemistry', 'quantum', 'brain', 'dna', 'gene', 'genes', 'genetic',
                       'math', 'mathematics', 'mathematician', 'theory', 'theorem', 'evolution', 'species',
                       'fossil', 'cells', 'molecule', 'particle', 'experiment', 'discovered', 'discovery',
                       'archaeologists', 'ancient', 'ocean', 'animals', 'bacteria'],
    'Health/Medicine':['health', 'medical', 'medicine', 'cancer', 'disease', 'diseases', 'drug', 'drugs', 'fda',
                       'vaccine', 'vaccines', 'covid', 'covid-19', 'coronavirus', 'virus', 'pandemic', 'patients',
                       'hospital', 'doctors', 'diet', 'food', 'obesity', 'alzheimer', "alzheimer's",
                       'mental health', 'depression', 'exercise', 'heart disease', 'heart attack', 'treatment',
                       'therapy', 'aging', 'longevity', 'nutrition', 'ozempic', 'sleep apnea',
                       'sleep deprivation'],
    'Energy/Climate': ['energy', 'solar', 'nuclear', 'oil', 'natural gas', 'electric', 'electricity', 'ev', 'evs',
                       'battery storage', 'climate', 'climate change', 'carbon', 'emissions', 'renewable',
                       'renewables', 'wind power', 'power grid', 'fusion', 'coal', 'heat pump', 'heat pumps',
                       'heatwave', 'drinking water', 'global warming', 'hydrogen', 'environment', 'pollution'],
    'Transport':      ['car', 'cars', 'self-driving', 'autonomous', 'waymo', 'vehicle', 'vehicles', 'flight',
                       'flights', 'airline', 'airlines', 'boeing', 'airbus', 'plane', 'planes', 'aircraft', 'drone',
                       'drones', 'train', 'trains', 'rail', 'bike', 'bikes', 'traffic', 'transit'],
    'Politics/World': ['government', 'congress', 'senate', 'election', 'elections', 'trump', 'biden', 'obama',
                       'president', 'white house', 'china', 'chinese', 'russia', 'russian', 'ukraine', 'iran',
                       'israel', 'india', 'eu', 'europe', 'european', 'uk', 'u.s', 'usa', 'america',
                       'american', 'americans', 'war', 'military', 'pentagon', 'democracy',
                       'police', 'immigration', 'nato', 'germany', 'japan', 'canada', 'france',
                       'california', 'taiwan', 'fbi', 'nsa', 'cia', 'doge'],
    'Law/Regulation': ['law', 'laws', 'court', 'courts', 'lawsuit', 'sues', 'sued', 'judge', 'regulation',
                       'regulations', 'regulators', 'policy', 'ban', 'bans', 'banned', 'patent', 'patents',
                       'copyright', 'gdpr', 'ftc', 'doj', 'supreme court', 'legal', 'illegal', 'rights',
                       'censorship'],
    'Economy/Finance':['economy', 'economic', 'economics', 'market', 'markets', 'stock', 'stocks', 'inflation',
                       'tax', 'taxes', 'tariff', 'tariffs', 'money', 'price', 'prices', 'pricing', 'cost',
                       'costs', 'bank', 'banks', 'banking', 'finance', 'financial', 'interest rates',
                       'recession', 'debt', 'billion', 'million', 'trade', 'payments', 'housing', 'rent',
                       'wealth', 'income', 'investing', 'stripe', 'fintech'],
    'Career/Work':    ['job', 'jobs', 'career', 'careers', 'hiring', 'interview', 'interviews', 'remote',
                       'salary', 'salaries', 'manager', 'managers', 'management', 'engineers', 'engineer',
                       'productivity', 'work', 'working', 'workers', 'employees', 'office', 'team', 'teams',
                       'resume', 'freelance', 'burnout', 'hire', 'fired', 'leadership', 'meetings'],
    'Media/Culture':  ['music', 'art', 'artist', 'artists', 'book', 'books', 'film', 'films', 'movie', 'movies',
                       'youtube', 'podcast', 'spotify', 'tv', 'television', 'news', 'journalism', 'media',
                       'social media', 'reddit', 'wikipedia', 'novel', 'writing', 'writer', 'reading', 'blog',
                       'blogging', 'photography', 'photo', 'photos', 'video', 'videos', 'audio', 'radio',
                       'culture', 'history', 'historical', 'museum', 'magazine', 'newsletter', 'comics',
                       'anime', 'poetry', 'fiction', 'sci-fi', 'mastodon', 'bluesky', 'substack'],
    'Education':      ['education', 'school', 'schools', 'students', 'student', 'university', 'universities',
                       'college', 'teaching', 'teachers', 'learn', 'learning', 'course', 'courses', 'tutorial',
                       'guide', 'kids', 'children', 'phd', 'stanford', 'harvard', 'explained',
                       'introduction', 'beginners'],
    'Design/UX':      ['design', 'designer', 'designers', 'ux', 'ui', 'font', 'fonts', 'typography', 'figma',
                       'interface', 'color', 'colors', 'icons', 'usability', 'accessibility', 'visual',
                       'interactive', 'animation'],
    'Gaming':         ['game', 'games', 'gaming', 'nintendo', 'steam', 'playstation', 'xbox', 'chess', 'puzzle',
                       'minecraft', 'doom', 'retro', 'emulator', 'gamedev', 'game engine', 'multiplayer'],
    'Apps/Tools':     ['app', 'apps', 'tool', 'tools', 'software', 'platform', 'extension', 'plugin', 'plugins',
                       'generator', 'tracker', 'converter', 'calculator', 'alternative', 'built',
                       'build', 'building', 'launch', 'launches', 'released', 'release', 'version', 'beta',
                       'service', 'product', 'notes', 'email', 'calendar', 'chat', 'automation',
                       'workflow', 'template', 'templates', 'bot', 'utility', 'system', 'systems'],
}


def _keyword_regex(words):
    return r'\b(?:' + '|'.join(re.escape(w) for w in words) + r')\b'


TOPIC_REGEX = {topic: _keyword_regex(words) for topic, words in TOPIC_KEYWORDS.items()}

# Topic used only when no other topic matched (its words like 'built', 'tool', 'app' are so common
# they would otherwise beat specific topics, e.g. "I built a Rust CLI tool" -> Apps/Tools).
FALLBACK_TOPIC = 'Apps/Tools'

# Stuff removed from the title before topic matching (prefix + tags).
# Built from PREFIX_PATTERNS / TAG_PATTERNS so new prefixes or tags are stripped automatically.
# 'HN Who' is left out: only "Ask HN:" is stripped there, so "Who is hiring" still counts for Career/Work.
_STRIP_FOR_TOPIC = (r'^(?:' + '|'.join(p for name, p in PREFIX_PATTERNS.items() if name != 'HN Who')
                    + r')\s*:?\s*|' + '|'.join(TAG_PATTERNS.values()))


def engineer_title_features(data: pd.DataFrame, title_col: str = 'title') -> pd.DataFrame:
    """Return a DataFrame (same index as `data`) with engineered title columns:

    - prefix:     'HN Who' / 'Show HN' / 'Ask HN' / 'Tell HN' / 'Launch HN' / 'Other'
    - is_hn_who:  True for the monthly "Who is hiring?" / "Who wants to be hired?" / "Freelancer?" threads
    - title_tag:  'year' / 'video' / 'pdf', joined with '+' if several, else 'none'
    - title_len:  number of characters in the title (leading/trailing whitespace removed)
    - title_words: number of words in the title ("Show HN: I built a tool" -> 6)
    - caps_ratio: share of letters that are uppercase (0.0 if no letters)
    - main_topic: topic with the most keyword hits; FALLBACK_TOPIC only if no other topic matched;
                  'Other' if nothing matched at all
    """
    t = data[title_col].fillna('').astype(str).str.strip()

    # prefix: first matching pattern at the start of the title wins
    conditions = [t.str.match(p, case=False) for p in PREFIX_PATTERNS.values()]
    prefix = np.select(conditions, list(PREFIX_PATTERNS.keys()), default='Other')
    is_hn_who = prefix == 'HN Who'

    # title_tag: vectorized instead of a row-wise apply
    tag_str = pd.Series('', index=t.index)
    for name, pattern in TAG_PATTERNS.items():
        hit = t.str.contains(pattern, case=False, regex=True)
        tag_str = tag_str.where(~hit, tag_str + '+' + name)
    title_tag = tag_str.str.lstrip('+').replace('', 'none')

    # title_len / title_words
    title_len = t.str.len()
    title_words = t.str.count(r'\S+')

    # caps_ratio: uppercase letters / all letters
    upper = t.str.count(r'[A-Z]')
    letters = t.str.count(r'[A-Za-z]')
    caps_ratio = (upper / letters.replace(0, np.nan)).fillna(0.0).round(3)

    # main_topic: drop "Show HN:" prefix and [video]/[pdf]/(2019) tags so they don't skew matching
    body = t.str.replace(_STRIP_FOR_TOPIC, ' ', case=False, regex=True)
    scores = pd.DataFrame(
        {topic: body.str.count(rx, flags=re.IGNORECASE) for topic, rx in TOPIC_REGEX.items()},
        index=t.index,
    )
    specific = scores.drop(columns=FALLBACK_TOPIC)
    main_topic = np.select(
        [specific.max(axis=1) > 0, scores[FALLBACK_TOPIC] > 0],  # a specific topic matched / only fallback did
        [specific.idxmax(axis=1), FALLBACK_TOPIC],
        default='Other',                                           # nothing matched
    )

    return pd.DataFrame(
        {
            'prefix': prefix,
            'is_hn_who': is_hn_who,
            'title_tag': title_tag,
            'title_len': title_len,
            'title_words': title_words,
            'caps_ratio': caps_ratio,
            'main_topic': main_topic,
        },
        index=data.index,
    )


# ---------------------------------------------------------------------------
# URL features
# ---------------------------------------------------------------------------

# Origin categories by domain. A URL gets the FIRST category whose list matches its domain,
# so more specific categories (App Store: 'apps.apple.com') come before broader ones ('apple.com').
# Subdomains count too: 'blog.github.com' matches 'github.com'.
# Entries like 'edu' or 'gov' match by ending ('stanford.edu', 'nasa.gov').
# '*' stands for a 2-letter country code: 'edu.*' matches 'unimelb.edu.au', 'gov.*' matches 'gov.br'.
URL_ORIGIN = {
    'App Store':      ['apps.apple.com', 'play.google.com', 'chromewebstore.google.com', 'addons.mozilla.org',
                       'marketplace.visualstudio.com', 'producthunt.com'],
    'Package Registry': ['npmjs.com', 'pypi.org', 'crates.io', 'pkg.go.dev', 'rubygems.org', 'hub.docker.com',
                       'packagist.org', 'nuget.org'],
    'Code Repo':      ['github.com', 'gitlab.com', 'codeberg.org', 'sr.ht', 'bitbucket.org', 'sourceforge.net',
                       'gitee.com'],
    'AI Hub':         ['huggingface.co', 'replicate.com', 'kaggle.com', 'paperswithcode.com'],
    'Academic':       ['arxiv.org', 'doi.org', 'acm.org', 'ieee.org', 'nature.com', 'science.org',
                       'sciencedirect.com', 'springer.com', 'researchgate.net', 'biorxiv.org', 'medrxiv.org',
                       'ncbi.nlm.nih.gov', 'pnas.org', 'cell.com', 'thelancet.com', 'nejm.org', 'plos.org',
                       'openreview.net', 'semanticscholar.org', 'ssrn.com', 'edu', 'edu.*', 'ac.*'],
    'Video':          ['youtube.com', 'youtu.be', 'vimeo.com', 'twitch.tv', 'tiktok.com', 'dailymotion.com'],
    'Social/Forum':   ['twitter.com', 'x.com', 'reddit.com', 'news.ycombinator.com', 'bsky.app', 'mastodon.social',
                       'lemmy.ml', 'lemmy.world', 'linkedin.com', 'threads.net', 'facebook.com', 'instagram.com',
                       'lobste.rs', 'stackoverflow.com', 'stackexchange.com', 'quora.com', 'discord.com',
                       'discourse.org', 'tildes.net'],
    # Free hosting where Show HN demos / web apps usually live (not blogs)
    'Static Hosting': ['github.io', 'gitlab.io', 'pages.dev', 'netlify.app', 'vercel.app', 'notion.site',
                       'fly.dev', 'onrender.com', 'herokuapp.com', 'replit.app', 'surge.sh', 'glitch.me'],
    'Blog Platform':  ['medium.com', 'substack.com', 'dev.to', 'hashnode.dev', 'wordpress.com', 'blogspot.com',
                       'ghost.io', 'bearblog.dev', 'write.as', 'tumblr.com', 'posthaven.com', 'micro.blog'],
    'Wiki/Docs':      ['wikipedia.org', 'wikimedia.org', 'docs.google.com', 'readthedocs.io', 'readthedocs.org',
                       'gitbook.io', 'developer.mozilla.org', 'archive.org', 'archive.ph', 'archive.is'],
    'Big Tech':       ['blog.google', 'googleblog.com', 'research.google', 'apple.com', 'microsoft.com',
                       'engineering.fb.com', 'ai.meta.com', 'aws.amazon.com', 'openai.com', 'anthropic.com',
                       'deepmind.google', 'blog.cloudflare.com', 'netflixtechblog.com', 'nvidia.com'],
    'News/Magazine':  ['nytimes.com', 'theguardian.com', 'bbc.com', 'bbc.co.uk', 'reuters.com', 'bloomberg.com',
                       'wsj.com', 'washingtonpost.com', 'cnn.com', 'cnbc.com', 'apnews.com', 'npr.org', 'ft.com',
                       'economist.com', 'theatlantic.com', 'newyorker.com', 'axios.com', 'politico.com',
                       'theverge.com', 'arstechnica.com', 'techcrunch.com', 'wired.com', 'theregister.com',
                       '404media.co', 'engadget.com', 'zdnet.com', 'businessinsider.com', 'forbes.com',
                       'fortune.com', 'vice.com', 'vox.com', 'qz.com', 'theinformation.com', 'semafor.com',
                       'scitechdaily.com', 'phys.org', 'sciencedaily.com', 'newscientist.com', 'quantamagazine.org',
                       'scientificamerican.com', 'nautil.us', 'aeon.co', 'technologyreview.com',
                       'hackster.io', 'cnx-software.com', 'tomshardware.com', 'anandtech.com', 'phoronix.com',
                       'lwn.net', 'venturebeat.com', 'thenextweb.com', 'restofworld.org', 'propublica.org',
                       'latimes.com', 'nbcnews.com', 'cbsnews.com', 'abcnews.go.com', 'aljazeera.com',
                       'dw.com', 'spiegel.de', 'lemonde.fr', 'japantimes.co.jp', 'scmp.com', 'theconversation.com',
                       'bleepingcomputer.com', 'krebsonsecurity.com', 'theintercept.com', 'slate.com',
                       'time.com', 'usatoday.com', 'independent.co.uk', 'telegraph.co.uk'],
    'Government':     ['gov', 'gov.*', 'gob.*', 'gouv.fr', 'bund.de', 'europa.eu', 'mil', 'gc.ca'],
}


def _domain_regex(domains):
    # re.escape turns '*' into '\*'; swap that for "any 2-letter country code"
    parts = [re.escape(d).replace(r'\*', '[a-z]{2}') for d in domains]
    return r'(?:^|\.)(?:' + '|'.join(parts) + r')$'


URL_ORIGIN_REGEX = {origin: _domain_regex(domains) for origin, domains in URL_ORIGIN.items()}


def engineer_url_features(data: pd.DataFrame, url_col: str = 'url') -> pd.DataFrame:
    """Return a DataFrame (same index as `data`) with engineered URL columns:

    - has_url:          False for HN text posts (Ask HN etc. usually have no link)
                        and for anything that isn't a real link (no 'https://' etc.)
    - url_domain:       host without 'www.' (e.g. 'github.com'), 'none' if no URL
    - url_tld:          last part of the domain ('com', 'org', 'io', 'de', ...)
    - url_origin:       category from URL_ORIGIN, 'HN Self-Post' if no URL,
                        'Homepage' for a bare site root (often product launches), else 'Other Site'
    - url_path_depth:   number of path segments ('/a/b/c' -> 3)
    - url_is_homepage:  True if the link points to the site root
    - url_year:         year found in the path like '/2024/12/' (blogs / news), else <NA>
    - url_is_pdf:       True if the link ends in .pdf
    """
    u = data[url_col].fillna('').astype(str).str.strip()

    # scheme is required ('https://', 'http://', 'ftp://', ...), so plain text isn't treated as a URL;
    # an optional 'user:pass@' login part is skipped so it doesn't end up as the domain
    parts = u.str.extract(
        r'^[a-z][a-z0-9+.-]*://(?:[^/?#@]+@)?(?:www\.)?(?P<domain>[^/:?#]+)(?::\d+)?(?P<path>[^?#]*)',
        flags=re.IGNORECASE,
    )
    has_url = parts['domain'].notna()
    domain = parts['domain'].fillna('').str.lower()
    path = parts['path'].fillna('')

    url_tld = domain.str.extract(r'\.([a-z0-9-]+)$', expand=False).fillna('none')
    path_depth = path.str.strip('/').str.split('/').str.len().where(path.str.strip('/').ne(''), 0)
    is_homepage = has_url & path_depth.eq(0)

    url_year = pd.to_numeric(
        path.str.extract(r'/((?:19|20)\d{2})(?:/|-|_|$)', expand=False), errors='coerce'
    ).astype('Int64')
    is_pdf = path.str.lower().str.endswith('.pdf')

    # origin: first matching category wins (np.select picks the first True condition)
    conditions = ([~has_url]
                  + [domain.str.contains(rx, regex=True) for rx in URL_ORIGIN_REGEX.values()]
                  + [is_homepage])
    choices = ['HN Self-Post'] + list(URL_ORIGIN_REGEX.keys()) + ['Homepage']
    url_origin = np.select(conditions, choices, default='Other Site')

    return pd.DataFrame(
        {
            'has_url': has_url,
            'url_domain': domain.where(has_url, 'none'),
            'url_tld': url_tld.where(has_url, 'none'),
            'url_origin': url_origin,
            'url_path_depth': path_depth.astype(int),
            'url_is_homepage': is_homepage,
            'url_year': url_year,
            'url_is_pdf': is_pdf,
        },
        index=data.index,
    )
