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

PREFIX_PATTERNS = {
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
    'AI/ML':          ['ai', 'a.i', 'llm', 'llms', 'gpt', 'gpt-4', 'gpt-5', 'chatgpt', 'openai', 'anthropic',
                       'claude', 'gemini', 'llama', 'mistral', 'deepseek', 'copilot', 'mcp', 'agentic',
                       'machine learning', 'deep learning', 'neural', 'transformer', 'transformers', 'diffusion',
                       'artificial intelligence', 'intelligence', 'agent', 'agents', 'model', 'models',
                       'inference', 'rag', 'prompt', 'prompts', 'chatbot', 'embeddings', 'fine-tuning',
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
                       'refactoring', 'functional', 'language', 'languages', 'type', 'types', 'syntax',
                       'developer', 'developers', 'dev', 'software engineering', 'testing', 'tests',
                       'memory', 'performance', 'parser', 'interpreter', 'runtime', 'sdk', 'regex'],
    'Dev Tools':      ['git', 'github', 'gitlab', 'terminal', 'cli', 'editor', 'vim', 'neovim', 'emacs', 'vscode',
                       'vs code', 'ide', 'markdown', 'shell', 'bash', 'zsh', 'command line', 'command-line',
                       'npm', 'package manager', 'linter', 'devtools'],
    'Web':            ['web', 'browser', 'browsers', 'css', 'html', 'react', 'frontend', 'website', 'websites',
                       'chrome', 'firefox', 'safari', 'http', 'wasm', 'webassembly', 'node', 'nodejs', 'site',
                       'url', 'dns', 'domain', 'internet', 'online', 'search', 'seo', 'cloudflare', 'cdn'],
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
                       'hospital', 'doctors', 'sleep', 'diet', 'food', 'obesity', 'alzheimer', "alzheimer's",
                       'mental health', 'depression', 'exercise', 'heart', 'treatment', 'therapy', 'death',
                       'dies', 'aging', 'longevity', 'nutrition', 'ozempic'],
    'Energy/Climate': ['energy', 'solar', 'nuclear', 'oil', 'gas', 'electric', 'electricity', 'ev', 'evs',
                       'battery storage', 'climate', 'climate change', 'carbon', 'emissions', 'renewable',
                       'renewables', 'wind', 'power grid', 'grid', 'fusion', 'coal', 'water', 'heat',
                       'global warming', 'hydrogen', 'environment', 'pollution'],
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

# Stuff removed from the title before topic matching (prefix + tags)
_STRIP_FOR_TOPIC = r'^(?:show|ask|tell|launch) hn\s*:?\s*|' + '|'.join(TAG_PATTERNS.values())


def engineer_title_features(data: pd.DataFrame, title_col: str = 'title') -> pd.DataFrame:
    """Return a DataFrame (same index as `data`) with engineered title columns:

    - prefix:     'Show HN' / 'Ask HN' / 'Tell HN' / 'Launch HN' / 'Other'
    - title_tag:  'year' / 'video' / 'pdf', joined with '+' if several, else 'none'
    - title_len:  number of characters in the (stripped) title
    - caps_ratio: share of letters that are uppercase (0.0 if no letters)
    - main_topic: topic with the most keyword hits, else 'Other'
    """
    t = data[title_col].fillna('').str.strip()

    # prefix: first matching pattern at the start of the title wins
    conditions = [t.str.match(p, case=False) for p in PREFIX_PATTERNS.values()]
    prefix = np.select(conditions, list(PREFIX_PATTERNS.keys()), default='Other')

    # title_tag: vectorized instead of a row-wise apply
    tag_str = pd.Series('', index=t.index)
    for name, pattern in TAG_PATTERNS.items():
        hit = t.str.contains(pattern, case=False, regex=True)
        tag_str = tag_str.where(~hit, tag_str + '+' + name)
    title_tag = tag_str.str.lstrip('+').replace('', 'none')

    # title_len
    title_len = t.str.len()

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
    main_topic = scores.idxmax(axis=1).where(scores.max(axis=1) > 0, 'Other')

    return pd.DataFrame(
        {
            'prefix': prefix,
            'title_tag': title_tag,
            'title_len': title_len,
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
                       'openreview.net', 'semanticscholar.org', 'ssrn.com', 'edu', 'ac.uk', 'ac.jp'],
    'Video':          ['youtube.com', 'youtu.be', 'vimeo.com', 'twitch.tv', 'tiktok.com', 'dailymotion.com'],
    'Social/Forum':   ['twitter.com', 'x.com', 'reddit.com', 'news.ycombinator.com', 'bsky.app', 'mastodon.social',
                       'lemmy.ml', 'lemmy.world', 'linkedin.com', 'threads.net', 'facebook.com', 'instagram.com',
                       'lobste.rs', 'stackoverflow.com', 'stackexchange.com', 'quora.com', 'discord.com',
                       'discourse.org', 'tildes.net'],
    'Blog Platform':  ['medium.com', 'substack.com', 'dev.to', 'hashnode.dev', 'wordpress.com', 'blogspot.com',
                       'ghost.io', 'github.io', 'bearblog.dev', 'write.as', 'tumblr.com', 'notion.site',
                       'pages.dev', 'netlify.app', 'vercel.app', 'posthaven.com', 'micro.blog'],
    'Wiki/Docs':      ['wikipedia.org', 'wikimedia.org', 'docs.google.com', 'readthedocs.io', 'readthedocs.org',
                       'gitbook.io', 'developer.mozilla.org', 'archive.org', 'archive.ph', 'archive.is'],
    'Big Tech Blog':  ['blog.google', 'googleblog.com', 'research.google', 'apple.com', 'microsoft.com',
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
    'Government':     ['gov', 'gov.uk', 'europa.eu', 'mil', 'gc.ca', 'gov.au'],
}


def _domain_regex(domains):
    return r'(?:^|\.)(?:' + '|'.join(re.escape(d) for d in domains) + r')$'


URL_ORIGIN_REGEX = {origin: _domain_regex(domains) for origin, domains in URL_ORIGIN.items()}


def engineer_url_features(data: pd.DataFrame, url_col: str = 'url') -> pd.DataFrame:
    """Return a DataFrame (same index as `data`) with engineered URL columns:

    - has_url:          False for HN text posts (Ask HN etc. usually have no link)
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
    has_url = u.ne('')

    parts = u.str.extract(r'^(?:[a-z]+://)?(?:www\.)?(?P<domain>[^/:?#]+)(?::\d+)?(?P<path>[^?#]*)',
                          flags=re.IGNORECASE)
    domain = parts['domain'].fillna('').str.lower()
    path = parts['path'].fillna('')

    url_tld = domain.str.extract(r'\.([a-z0-9-]+)$', expand=False).fillna('none')
    path_depth = path.str.strip('/').str.split('/').str.len().where(path.str.strip('/').ne(''), 0)
    is_homepage = has_url & path_depth.eq(0)

    url_year = pd.to_numeric(
        path.str.extract(r'/((?:19|20)\d{2})(?:/|-|$)', expand=False), errors='coerce'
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
