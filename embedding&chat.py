import os
from dotenv import load_dotenv

load_dotenv()
import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from sklearn.feature_extraction.text import CountVectorizer
from IPython.display import Markdown

OPENROUTER_BASE = "https://openrouter.ai/api/v1"
EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
CHAT_MODEL = "nvidia/nemotron-3.5-lightning:free"
VIRAL_POINT = 100
WINDOW_DAYS = 14
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

embedding_model = OpenAIEmbeddings(
    model=EMBED_MODEL,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base=OPENROUTER_BASE,
    check_embedding_ctx_length=False,
    chunk_size=64,
    max_retries=6,
)

llm = ChatOpenAI(
    model=_MODEL,
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base=OPENROUTER_BASE,
    temperature=0.1,
    max_retries=6,
)
now = pd.Timestamp.now(tz="UTC")
cutoff = now - pd.Timedelta(days=WINDOW_DAYS)
print("newest post:", test["datetime_utc"].max(), "| window starts:", cutoff)

recent = test[test["datetime_utc"] >= cutoff].copy()
recent[["domain", "title"]] = transform_features(recent)[["domain", "title"]]
if recent.empty:
    raise ValueError(
        "No posts in the window. Scrape the missing dates, append to hacker_df, "
        "then re-run the baseline cell."
    )

recent[["points", "num_comments"]] = (
    recent[["points", "num_comments"]].fillna(0).astype(int)
)
subset = recent[recent["points"] > VIRAL_POINT]
docs = [
    Document(
        page_content=f"{r.title} ({r.domain})",
        metadata={
            "id": str(r.id),
            "title": r.title,
            "domain": r.domain,
            "points": int(r.points),
            "num_comments": int(r.num_comments),
            "created_at_i": int(r.created_at_i),
        },
    )
    for r in subset.itertuples()
]

vectorstore = Chroma(
    collection_name="hn_recent",
    embedding_function=embedding_model,
    persist_directory="./chroma_openrouter",
)

existing = set(vectorstore.get()["ids"])
new_docs = [d for d in docs if d.metadata["id"] not in existing]
print(f"{len(docs)} candidate posts, {len(new_docs)} new to embed")

for i in range(0, len(new_docs), VIRAL_POINT):
    batch = new_docs[i : i + VIRAL_POINT]
    vectorstore.add_documents(batch, ids=[d.metadata["id"] for d in batch])
def ask(question: str, k: int = 25) -> str:
    """Topical follow-ups over the embedded viral posts, e.g. 'what's being said about AI coding agents?'"""
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": k,
            "filter": {
                "$and": [
                    {"created_at_i": {"$gte": int(cutoff.timestamp())}},
                    {"points": {"$gt": VIRAL_POINT}},
                ]
            },
        }
    )
    hits = retriever.invoke(question)
    if not hits:
        return "No matching viral posts in the window."
    context = "\n".join(
        f"- [{d.metadata['points']} pts, {d.metadata['num_comments']} comments] "
        f"{d.metadata['title']} ({d.metadata['domain']})"
        for d in hits
    )
    prompt = f"""Answer strictly from these Hacker News posts (viral, last {WINDOW_DAYS} days):

{context}

Question: {question}
Answer:"""
    return llm.invoke(prompt).content


Markdown(ask("For the viral posts, what are their common topics?"))
