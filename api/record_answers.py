"""Record answers to the suggested questions, for people running the API without a key.

Run ``SERVING_URI=sample_data/serving python -m api.record_answers`` with
``OPENROUTER_API_KEY`` set, after ``serving.snapshot``. It makes one paid
``/ask`` call per question.
"""

import pandas as pd

from api import fast
from hacker_news_insights.serving import store
from hacker_news_insights.serving.embeddings import CHAT_MODEL, make_client

# The questions both front-ends suggest (web/src/views/ask.ts and frontend/app.py).
SUGGESTED_QUESTIONS = (
    "For the viral posts, what are their common topics?",
    "What are people saying about AI coding agents?",
    "Which posts are about security?",
    "What kinds of Show HN projects are among the viral posts?",
    "Which posts are about programming languages?",
)


def main() -> None:
    """Ask every suggested question, store the answers and print them for review."""
    client = make_client()
    if client is None:
        raise ValueError("set OPENROUTER_API_KEY to record answers")
    stories = fast.get_scored_stories()
    embeddings = fast.get_embeddings()
    rows = []
    for question in SUGGESTED_QUESTIONS:
        response = fast.ask(
            fast.AskRequest(question=question), stories, embeddings, client
        )
        rows.append(
            {
                "question": question,
                "answer": response.answer,
                "source_ids": [source.id for source in response.sources],
                "chat_model": CHAT_MODEL,
                "recorded_at": pd.Timestamp.now(tz="UTC").floor("s"),
            }
        )
        print(f"## {question}\n{response.answer}\n")
    store.write_parquet(pd.DataFrame(rows), fast.ANSWERS_FILE)


if __name__ == "__main__":
    main()
