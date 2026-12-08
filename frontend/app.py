import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from frontend.chatbot import ask
from frontend.predictor import render_predictor


st.set_page_config(
    page_title="HN Insights | Predicting Virality",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.75rem;
        max-width: 1400px;
    }
    </style>
    <div style="padding: 0.1rem 0 0.35rem 0;">
        <div style="
            color: #B85A36;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 2px;
            margin-bottom: 0.25rem;
        ">
            HN INSIGHTS
        </div>
        <h1 style="
            font-size: 2.35rem;
            font-weight: 750;
            letter-spacing: -1.2px;
            line-height: 1.15;
            margin: 0 0 0.35rem 0;
        ">
            Can this Hacker News story go viral?
        </h1>
        <p style="
            color: #69645B;
            font-size: 0.98rem;
            max-width: 820px;
            line-height: 1.5;
            margin: 0;
        ">
            Assess a story’s viral potential: stories over 100 points (or at least 3 days old) are classified by their actual points, while fresh stories at or under 100 points are classified by the model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

predictor_tab, score_tab, chatbot_tab = st.tabs(
    ["Predict", "How it works", "Ask HN"]
)

with predictor_tab:
    render_predictor()

with score_tab:
    st.html(
        """
        <div style="padding: 0.5rem 0 0.85rem;">
            <h2 style="font-size: 1.85rem; font-weight: 700;
                       letter-spacing: -0.8px; color: #24221E;
                       margin: 0 0 0.35rem 0;">
                How it works
            </h2>
            <p style="color: #69645B; font-size: 0.96rem;
                      max-width: 680px; line-height: 1.5; margin: 0;">
                <strong>Viral = 100+ points</strong> on Hacker News. Our model
                scores new stories before the votes roll in.
            </p>
        </div>
        """
    )

    col_score, col_status, col_why = st.columns(3, gap="medium")

    with col_score:
        st.html(
            """
            <div style="
                background: #F7F4ED;
                border: 1px solid #DCD5C9;
                border-top: 3px solid #B85A36;
                border-radius: 8px;
                padding: 1.1rem 1.2rem;
                min-height: 235px;
            ">
                <div style="color: #24221E; font-size: 1.02rem;
                            font-weight: 700; margin-bottom: 0.8rem;">
                    📊 The score (0.00 – 1.00)
                </div>

                <div style="margin-bottom: 0.85rem;">
                    <div style="display: flex; justify-content: space-between;
                                font-size: 0.75rem; font-weight: 700;
                                color: #69645B; margin-bottom: 0.3rem;">
                        <span>0.00 · Quiet</span>
                        <span>0.50</span>
                        <span>1.00 · Strong</span>
                    </div>
                    <div style="height: 12px; border-radius: 999px;
                                background: linear-gradient(90deg, #66849A 0%, #B85A36 60%, #2E7D5B 100%);
                                position: relative;">
                        <div style="position: absolute; left: 50%; top: -3px;
                                    width: 2px; height: 18px;
                                    background: #24221E; opacity: 0.35;"></div>
                    </div>
                </div>

                <div style="color: #4F4B43; font-size: 0.88rem; line-height: 1.55;">
                    Ranks viral signals from the headline, site, timing &amp; author.<br><br>
                    <strong>Not a % chance:</strong> 0.60 &ne; 60%.
                </div>
            </div>
            """
        )

    with col_status:
        st.html(
            """
            <div style="
                background: #F7F4ED;
                border: 1px solid #DCD5C9;
                border-top: 3px solid #2E7D5B;
                border-radius: 8px;
                padding: 1.1rem 1.2rem;
                min-height: 235px;
            ">
                <div style="color: #24221E; font-size: 1.02rem;
                            font-weight: 700; margin-bottom: 0.75rem;">
                    🏷️ Status labels
                </div>

                <div style="display: flex; flex-direction: column; gap: 0.55rem;">
                    <div style="display: flex; align-items: center; gap: 0.55rem;">
                        <span style="display:inline-block;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.75rem;font-weight:700;background:#2E7D5B;color:#FFFFFF;white-space:nowrap;">Already viral</span>
                        <span style="font-size:0.86rem;color:#4F4B43;">Over 100 points on HN</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 0.55rem;">
                        <span style="display:inline-block;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.75rem;font-weight:700;background:rgba(184,90,54,0.14);color:#9A4322;border:1px solid rgba(184,90,54,0.45);white-space:nowrap;">Likely viral</span>
                        <span style="font-size:0.86rem;color:#4F4B43;">Predicted to take off</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 0.55rem;">
                        <span style="display:inline-block;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.75rem;font-weight:700;background:rgba(102,132,154,0.15);color:#425B6E;border:1px solid rgba(102,132,154,0.35);white-space:nowrap;">Not likely viral</span>
                        <span style="font-size:0.86rem;color:#4F4B43;">Predicted to stay &le; 100</span>
                    </div>
                    <div style="display: flex; align-items: center; gap: 0.55rem;">
                        <span style="display:inline-block;padding:0.15rem 0.55rem;border-radius:999px;font-size:0.75rem;font-weight:700;background:rgba(105,100,91,0.13);color:#524E47;border:1px solid rgba(105,100,91,0.30);white-space:nowrap;">Not viral</span>
                        <span style="font-size:0.86rem;color:#4F4B43;">3+ days old, &le; 100 pts</span>
                    </div>
                </div>
            </div>
            """
        )

    with col_why:
        st.html(
            """
            <div style="
                background: #F7F4ED;
                border: 1px solid #DCD5C9;
                border-top: 3px solid #66849A;
                border-radius: 8px;
                padding: 1.1rem 1.2rem;
                min-height: 235px;
            ">
                <div style="color: #24221E; font-size: 1.02rem;
                            font-weight: 700; margin-bottom: 0.8rem;">
                    🤖 Explore &amp; Ask HN
                </div>

                <div style="display: flex; flex-direction: column; gap: 0.85rem;
                            font-size: 0.88rem; color: #4F4B43; line-height: 1.5;">
                    <div style="display: flex; align-items: flex-start; gap: 0.55rem;">
                        <span style="font-size: 1.15rem; line-height: 1.2;">🔍</span>
                        <span><strong>Click any story</strong> in <em>Predict</em> to see what pushed its score up or down.</span>
                    </div>
                    <div style="display: flex; align-items: flex-start; gap: 0.55rem;">
                        <span style="font-size: 1.15rem; line-height: 1.2;">💬</span>
                        <span><strong>Ask HN</strong> chats with stories over 100 points from the last 14 days.</span>
                    </div>
                </div>
            </div>
            """
        )

SUGGESTED_QUESTIONS = [
    "For the viral posts, what are their common topics?",
    "What are people saying about AI coding agents?",
    "Which posts are about security?",
    "What kinds of Show HN projects are among the viral posts?",
    "Which posts are about programming languages?",
]


def _format_api_error(error: Exception) -> str:
    """Extract a concise error message from an API or request failure."""
    if isinstance(error, requests.HTTPError) and error.response is not None:
        try:
            detail = error.response.json().get("detail")
            if detail:
                return f"API error ({error.response.status_code}): {detail}"
        except ValueError:
            pass
    return f"Something went wrong: {error}"


def show_answer(question: str) -> None:
    """Ask the API and display its answer and source stories."""
    started = time.perf_counter()

    with st.spinner("Asking Hacker News..."):
        try:
            body = ask(question)
        except Exception as error:
            st.error(_format_api_error(error))
            return

    elapsed = time.perf_counter() - started

    st.markdown(f"**Q:** {question}")
    st.subheader("Answer")
    st.markdown(body["answer"])

    sources = body.get("sources", [])
    st.caption(
        f"Answered in {elapsed:.1f} seconds from {len(sources)} stories."
    )

    if not sources:
        return

    st.subheader("Stories it drew from, most similar first")

    source_table = pd.DataFrame(sources)
    table = pd.DataFrame({
        "Title": source_table["title"].fillna("(Untitled)"),
        "Discussion": (
            "https://news.ycombinator.com/item?id="
            + source_table["id"].astype(str)
        ),
        "Link": source_table["url"],
        "Points": source_table["points"],
        "Posted": pd.to_datetime(
            source_table["created_at_i"], unit="s", utc=True
        ).dt.strftime("%d %b %H:%M UTC"),
        "Viral by": source_table["viral_source"],
    })

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Discussion": st.column_config.LinkColumn(
                "Discussion", display_text="HN thread"
            ),
            "Link": st.column_config.LinkColumn("Link"),
        },
    )


with chatbot_tab:
    st.header("Ask about the viral Hacker News posts")
    st.caption(
        "Each question is answered independently, using the stories over "
        "100 points from the last 14 days that are most similar to it. "
        "Off-topic requests receive a fixed reply."
    )

    st.info(
        "**A quick note:** Each question is answered independently, "
        "without memory of previous questions or answers. "
        "Make sure to include all the context you need in each question!"
    )

    st.write("Try a question")

    clicked = None
    for column, suggestion in zip(
        st.columns(len(SUGGESTED_QUESTIONS)),
        SUGGESTED_QUESTIONS,
    ):
        if column.button(suggestion, width="stretch"):
            clicked = suggestion

    with st.form("ask"):
        typed = st.text_area(
            "Or ask your own",
            placeholder="Ask anything about Hacker News stories...",
            max_chars=500,
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if clicked:
        show_answer(clicked)
    elif submitted and typed.strip():
        show_answer(typed.strip())
    elif submitted:
        st.warning("Type a question first.")
