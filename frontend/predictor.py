import html
from urllib.parse import urlparse

import altair as alt
import pandas as pd
import requests
import streamlit as st


from frontend.config import API_TIMEOUT_SECONDS, API_URL

PAGE_SIZE = 20
STALE_AFTER = pd.Timedelta(hours=48)  # the job runs daily; room for one missed run


@st.cache_data(ttl=300)
def get_stories():
    response = requests.get(
        f"{API_URL}/stories",
        timeout=API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return pd.DataFrame(response.json())


def get_story(story_id):
    response = requests.get(
        f"{API_URL}/stories/{story_id}",
        timeout=API_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


STATUS_PALETTE = {
    "Already viral": {
        "bg": "#2F6CA8",
        "fg": "#FFFFFF",
        "border": "#2F6CA8",
        "accent": "#2F6CA8",
    },
    "Likely viral": {
        "bg": "rgba(46, 125, 91, 0.14)",
        "fg": "#22604A",
        "border": "rgba(46, 125, 91, 0.45)",
        "accent": "#2E7D5B",
    },
    "Not likely viral": {
        "bg": "rgba(194, 74, 62, 0.12)",
        "fg": "#9E3328",
        "border": "rgba(194, 74, 62, 0.40)",
        "accent": "#C24A3E",
    },
    "Not viral": {
        "bg": "rgba(105, 100, 91, 0.13)",
        "fg": "#524E47",
        "border": "rgba(105, 100, 91, 0.30)",
        "accent": "#69645B",
    },
}


def virality_label(story):
    """Distinguish model predictions from observed performance."""
    viral = bool(story["viral"])

    if story.get("viral_source") == "points":
        return "Already viral" if viral else "Not viral"

    return "Likely viral" if viral else "Not likely viral"


def readable_feature(name):
    labels = {
        "title": "Headline wording",
        "title_len": "Headline length",
        "title_words": "Words in the headline",
        "caps_ratio": "Capital letters in headline",
        "is_question": "Headline is a question",
        "has_number": "Headline contains a number",
        "is_hn_who": "Monthly Who's Hiring / Freelancer thread",
        "prefix": "Story format (Ask HN, Show HN, etc.)",
        "title_tag": "Headline topic or format",
        "has_url": "Story includes an external link",
        "url_domain": "Website",
        "url_tld": "Website domain ending",
        "url_path_depth": "Link structure",
        "url_is_homepage": "Links to website homepage",
        "url_year": "Year in the link",
        "url_is_pdf": "Links to a PDF",
        "queue_1h": "Stories submitted in the previous hour",
        "queue_6h": "Stories submitted in the previous six hours",
        "same_domain_today": "Other stories from this website today",
        "same_url_today": "Other posts of this link today",
        "same_author_today": "Other stories by this author today",
        "author_post_count": "Author's previous stories",
        "author_recency": "Time since author's previous post",
        "author_days_active": "Author's active days",
        "author_is_new": "New author on Hacker News",
        "author_settled_posts": "Author's past stories with settled scores",
        "author_hit_rate": "Author's historical viral rate",
        "author_mean_log_points": "Author's average past story performance",
        "author_ever_viral": "Author has had a viral story before",
        "domain_n_posts": "Previous stories from this website",
        "domain_hit_rate": "Website's historical viral rate",
        "url_n_prior_posts": "Previous posts of this link",
        "hours_since_url_first_posted": "Time since this link first appeared",
        "url_best_prior_points": "Link's best previous score",
        "hour": "Hour posted (UTC)",
        "dow": "Day of week posted (UTC)",
    }
    return labels.get(
        name,
        name.replace("_", " ").strip().capitalize(),
    )


def render_story_analysis(story):
    prediction = story["prediction"]
    score = float(prediction["probability"])
    viral = bool(story["viral"])
    viral_source = story["viral_source"]
    shap_values = pd.Series(prediction["shap"], dtype=float)

    url = story.get("url")
    domain = urlparse(url).netloc.removeprefix("www.") if url else "Text post"

    if st.button("← Back to stories"):
        st.session_state["predictor_view"] = "list"
        st.session_state["predictor_table_version"] += 1
        st.rerun()

    st.markdown(
        """
        <div style="padding:1rem 0 0.5rem;">
            <div style="color:#B85A36;font-size:0.72rem;
                        font-weight:700;letter-spacing:2px;">
                STORY ANALYSIS
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title(story.get("title") or "(Untitled story)")
    st.caption(domain)

    hacker_news_url = f"https://news.ycombinator.com/item?id={story['id']}"

    links = []
    if url:
        links.append(f"[Read original article]({url})")
    links.append(f"[View discussion on Hacker News]({hacker_news_url})")
    st.markdown("\n\n".join(links))

    # Score and verdict: follow the API classification
    verdict = virality_label(story)
    if viral_source == "points":
        verdict_note = (
            "Based on observed points (more than 100 points), not the model score."
            if viral
            else "Settled story (at or under 100 points): judged on observed points."
        )
    else:
        verdict_note = (
            "Fresh story (at or under 100 points): classified using the model's "
            "validation threshold."
        )

    score_col, verdict_col = st.columns(2)

    with score_col:
        st.markdown(
            f"""
            <div style="
                box-sizing:border-box;
                min-height:145px;
                height:145px;
                padding:1rem 0;
                border-top:1px solid #C9C0B1;
                border-bottom:1px solid #C9C0B1;
                display:flex;
                flex-direction:column;
                justify-content:space-between;
            ">
                <div style="font-size:0.72rem;color:#69645B;
                            letter-spacing:1.5px;font-weight:700;">
                    VIRALITY SCORE
                </div>
                <div style="font-size:2.6rem;font-weight:750;
                            color:#B85A36;letter-spacing:-1.5px;">
                    {score:.2f}<span style="font-size:0.9rem;
                    color:#69645B;"> / 1.00</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with verdict_col:
        verdict_accent = STATUS_PALETTE.get(verdict, {}).get("accent", "#24221E")
        st.markdown(
            f"""
            <div style="
                box-sizing:border-box;
                min-height:145px;
                height:145px;
                padding:1rem 0;
                border-top:1px solid #C9C0B1;
                border-bottom:1px solid #C9C0B1;
                display:flex;
                flex-direction:column;
                justify-content:space-between;
            ">
                <div style="font-size:0.72rem;color:#69645B;
                            letter-spacing:1.5px;font-weight:700;">
                    VIRALITY VERDICT
                </div>
                <div style="font-size:1.55rem;font-weight:750;
                            color:{verdict_accent};">
                    {verdict}
                </div>
                <div style="font-size:0.78rem;color:#69645B;">
                    {verdict_note}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Understand the prediction
    st.markdown("#### Why this prediction?")

    top_factors = shap_values.reindex(
        shap_values.abs().sort_values(ascending=False).head(5).index
    )

    top_reasons = pd.DataFrame(
        {
            "Factor": [readable_feature(feature) for feature in top_factors.index],
            "Contribution": top_factors.values,
        }
    )

    max_abs = max(top_reasons["Contribution"].abs().max(), 0.01)

    rows = []
    for feature, contribution in top_reasons.itertuples(index=False, name=None):
        contribution = float(contribution)
        bar_width = abs(contribution) / max_abs * 45
        feature_name = html.escape(str(feature))

        if contribution >= 0:
            bar_style = (
                f"left:50%;width:{bar_width:.1f}%;"
                f"background:{STATUS_PALETTE['Likely viral']['accent']};"
            )
        else:
            bar_style = (
                f"right:50%;width:{bar_width:.1f}%;"
                f"background:{STATUS_PALETTE['Not likely viral']['accent']};"
            )

        rows.append(f"""
            <div style="
                display:grid;
                grid-template-columns:minmax(120px, 34%) minmax(100px, 1fr) 65px;
                align-items:center;
                gap:10px;
                min-height:38px;
            ">
                <div style="color:#24221E;font-size:0.82rem;
                            overflow-wrap:anywhere;">
                    {feature_name}
                </div>
                <div style="position:relative;height:14px;
                            background:#DCD5C9;border-radius:3px;">
                    <div style="position:absolute;left:50%;top:-4px;
                                height:22px;width:2px;
                                background:#24221E;z-index:2;"></div>
                    <div style="position:absolute;top:0;height:14px;
                                border-radius:3px;{bar_style}"></div>
                </div>
                <div style="text-align:right;font-size:0.8rem;
                            font-weight:700;color:#24221E;
                            font-variant-numeric:tabular-nums;">
                    {contribution:+.3f}
                </div>
            </div>
            """)

    st.html("""
        <div style="
            display:grid;
            grid-template-columns:minmax(120px, 34%) minmax(100px, 1fr) 65px;
            gap:10px;
            margin-bottom:8px;
        ">
            <div></div>
            <div style="display:flex;justify-content:space-between;
                        color:#69645B;font-size:0.7rem;font-weight:700;">
                <span>LOWERS SCORE</span>
                <span>RAISES SCORE</span>
            </div>
            <div></div>
        </div>
        """ + "".join(rows))

    st.caption(
        "These are the model's strongest contributing factors. "
        "They explain the prediction, but do not prove what caused a story's performance."
    )

    # Current performance
    points = int(story.get("points", 0))

    st.markdown("---")
    st.caption("POINTS AT TIME OF COLLECTION")
    st.markdown(f"**{points:,}**")
    st.caption(
        "The number of points recorded when this story was collected "
        "for our dataset. Its score on Hacker News may have changed since then."
    )

    # Advanced analysis
    with st.expander("Behind the prediction"):
        st.markdown("#### Full feature analysis")

        st.write("Explore how every feature contributed to the model's output.")

        reasons = pd.DataFrame(
            {
                "Feature": [readable_feature(feature) for feature in shap_values.index],
                "Contribution": shap_values.values,
            }
        )

        reasons["Direction"] = reasons["Contribution"].apply(
            lambda value: "Higher score" if value > 0 else "Lower score"
        )

        chart_data = reasons.sort_values(
            "Contribution",
            ascending=True,
        )
        feature_order = chart_data["Feature"].tolist()

        chart = (
            alt.Chart(chart_data)
            .mark_bar(cornerRadiusEnd=3)
            .encode(
                x=alt.X(
                    "Contribution:Q",
                    title="Contribution to model output",
                    axis=alt.Axis(grid=True),
                ),
                y=alt.Y(
                    "Feature:N",
                    sort=feature_order,
                    title=None,
                    axis=alt.Axis(
                        labelLimit=350, labelOverlap=False, labelSeparation=0
                    ),
                ),
                color=alt.Color(
                    "Direction:N",
                    scale=alt.Scale(
                        domain=["Higher score", "Lower score"],
                        range=[
                            STATUS_PALETTE["Likely viral"]["accent"],
                            STATUS_PALETTE["Not likely viral"]["accent"],
                        ],
                    ),
                    legend=alt.Legend(title=None),
                ),
                tooltip=[
                    "Feature",
                    alt.Tooltip("Contribution:Q", format="+.4f"),
                    "Direction",
                ],
            )
            .properties(height=620)
            .configure(
                background="#EEEAE0",
                view={"stroke": "transparent"},
                axis={
                    "domainColor": "#C9C0B1",
                    "gridColor": "#DCD5C9",
                    "labelColor": "#69645B",
                    "titleColor": "#69645B",
                },
            )
        )

        st.altair_chart(chart, width="stretch")

        st.markdown("#### All feature contributions")

        all_features = reasons[["Feature", "Contribution", "Direction"]].sort_values(
            "Contribution",
            key=lambda values: values.abs(),
            ascending=False,
        )

        st.dataframe(
            all_features,
            hide_index=True,
            width="stretch",
        )

        st.markdown("#### How the model calculates its output")

        base_value = float(prediction["base_value"])
        final_log_odds = base_value + shap_values.sum()

        col1, col2 = st.columns(2)
        col1.metric("Baseline output", f"{base_value:+.3f}")
        col2.metric("Final output", f"{final_log_odds:+.3f}")

        st.caption(
            "Feature contributions are added to the baseline to produce "
            "the final model output. These values are expressed in "
            "log-odds."
        )


def _story_domain(url):
    """Return a clean domain label for a story URL or text post."""
    if not url or pd.isna(url):
        return "Text post"
    netloc = urlparse(str(url)).netloc.removeprefix("www.")
    return netloc or "Text post"


def _verdict_badge_html(label):
    """Render a compact pill badge for a story's virality verdict."""
    style = STATUS_PALETTE.get(label, STATUS_PALETTE["Not viral"])
    safe_label = html.escape(str(label))
    return (
        f"<div style='text-align:center;'>"
        f"<span style='display:inline-block;padding:0.16rem 0.55rem;"
        f"border-radius:999px;font-size:0.78rem;font-weight:700;"
        f"background:{style['bg']};color:{style['fg']};"
        f"border:1px solid {style['border']};"
        f"white-space:nowrap;'>{safe_label}</span>"
        f"</div>"
    )


def render_predictor():
    if "predictor_view" not in st.session_state:
        st.session_state["predictor_view"] = "list"

    if "predictor_table_version" not in st.session_state:
        st.session_state["predictor_table_version"] = 0

    # Dedicated story analysis view
    if st.session_state["predictor_view"] == "analysis":
        try:
            with st.spinner("Loading story analysis..."):
                story = get_story(st.session_state["selected_story_id"])
        except requests.RequestException:
            st.error("We couldn't load this story's analysis.")
            if st.button("Back to stories"):
                st.session_state["predictor_view"] = "list"
                st.rerun()
            return

        render_story_analysis(story)
        return

    try:
        with st.spinner("Loading stories..."):
            stories = get_stories()
    except requests.RequestException:
        st.error("We couldn't connect to the prediction service.")
        return

    if stories.empty:
        st.info("No stories are currently available.")
        return

    newest = pd.to_datetime(stories["created_at_i"].max(), unit="s", utc=True)
    if pd.Timestamp.now(tz="UTC") - newest > STALE_AFTER:
        st.caption(f"Data as of {newest:%d %b %Y, %H:%M} UTC.")

    already_viral_count = int(
        ((stories["viral_source"] == "points") & stories["viral"]).sum()
    )
    likely_viral_count = int(
        ((stories["viral_source"] == "model") & stories["viral"]).sum()
    )
    not_likely_count = int(
        ((stories["viral_source"] == "model") & ~stories["viral"]).sum()
    )

    summary_cols = st.columns(4, gap="small")
    summary_cards = [
        (
            "STORIES (LAST 24H)",
            f"{len(stories):,}",
            "#24221E",
            "Click any title to inspect its score",
        ),
        (
            "ALREADY VIRAL",
            f"{already_viral_count:,}",
            STATUS_PALETTE["Already viral"]["accent"],
            "Already crossed 100 points on HN",
        ),
        (
            "LIKELY VIRAL",
            f"{likely_viral_count:,}",
            STATUS_PALETTE["Likely viral"]["accent"],
            "At or above 100 points, flagged by the model",
        ),
        (
            "NOT LIKELY VIRAL",
            f"{not_likely_count:,}",
            STATUS_PALETTE["Not likely viral"]["accent"],
            "Under 100 pts, below model cutoff",
        ),
    ]
    for col, (eyebrow, value, accent, note) in zip(summary_cols, summary_cards):
        with col:
            st.html(f"""
                <div style="
                    background:#F7F4ED;
                    border:1px solid #DCD5C9;
                    border-radius:8px;
                    padding:0.7rem 0.9rem;
                ">
                    <div style="font-size:0.68rem;font-weight:700;
                                letter-spacing:1.2px;color:#69645B;">
                        {eyebrow}
                    </div>
                    <div style="font-size:1.55rem;font-weight:750;
                                color:{accent};line-height:1.2;
                                margin:0.15rem 0;">
                        {value}
                    </div>
                    <div style="font-size:0.76rem;color:#69645B;">
                        {note}
                    </div>
                </div>
                """)

    # Search and filters on one compact row
    search_col, filter_col, slider_col = st.columns([2.2, 1.3, 1.5], gap="medium")

    with search_col:
        search = st.text_input(
            "Search stories",
            placeholder="Search by story title...",
            key="predictor_search",
        )

    filter_options = ["All", "Already viral", "Likely viral", "Not likely viral"]
    has_settled_non_viral = (
        (stories["viral_source"] == "points") & ~stories["viral"]
    ).any()
    if has_settled_non_viral:
        filter_options.append("Not viral")

    with filter_col:
        virality_filter = st.selectbox(
            "Virality status",
            filter_options,
            key="predictor_virality_filter",
        )

    with slider_col:
        score_range = st.slider(
            "Model score range",
            min_value=0.0,
            max_value=1.0,
            value=(0.0, 1.0),
            step=0.01,
            format="%.2f",
            key="predictor_score_range",
        )

    st.html(f"""
        <div style="
            background:#F7F4ED;
            border-left:3px solid {STATUS_PALETTE["Already viral"]["accent"]};
            padding:0.5rem 0.85rem;
            border-radius:0 6px 6px 0;
            font-size:0.84rem;
            color:#4F4B43;
            margin:0.15rem 0 0.45rem 0;
        ">
            <strong style="color:{STATUS_PALETTE["Already viral"]["accent"]};">Already viral</strong> stories have already passed <strong>100 points</strong> on Hacker News.
            <strong style="color:{STATUS_PALETTE["Likely viral"]["accent"]};">Likely viral</strong> stories are still at or below 100 points, but the model predicts strong viral potential.
        </div>
        """)

    # Global sorting controlled by clickable table headers
    sort_options = {
        "Story": "title",
        "Points": "points",
        "Model score": "probability",
        "Posted": "created_at_i",
    }

    if "predictor_header_sort" not in st.session_state:
        st.session_state["predictor_header_sort"] = "probability"
        st.session_state["predictor_header_ascending"] = False

    current_signature = (search, virality_filter, score_range)
    previous_signature = st.session_state.get("predictor_filter_signature")

    if previous_signature is not None and previous_signature != current_signature:
        st.session_state["predictor_page"] = 0

    st.session_state["predictor_filter_signature"] = current_signature

    # Apply search to the complete dataset
    filtered = stories.copy()

    if search:
        filtered = filtered[
            filtered["title"].str.contains(
                search,
                case=False,
                na=False,
                regex=False,
            )
        ]

    # Apply the model score range
    filtered = filtered[
        filtered["probability"].between(
            score_range[0],
            score_range[1],
        )
    ]

    # Filter by prediction type and observed performance
    if virality_filter == "Already viral":
        filtered = filtered[(filtered["viral_source"] == "points") & filtered["viral"]]
    elif virality_filter == "Likely viral":
        filtered = filtered[(filtered["viral_source"] == "model") & filtered["viral"]]
    elif virality_filter == "Not likely viral":
        filtered = filtered[(filtered["viral_source"] == "model") & ~filtered["viral"]]
    elif virality_filter == "Not viral":
        filtered = filtered[(filtered["viral_source"] == "points") & ~filtered["viral"]]

    if filtered.empty:
        st.info("No stories match your search and filters.")
        return

    # Create labels and domains using the API's classification and source
    filtered["prediction"] = filtered.apply(virality_label, axis=1)
    filtered["domain"] = filtered["url"].map(_story_domain)

    # Sort the entire filtered dataset before pagination
    sort_column = st.session_state["predictor_header_sort"]
    ascending = st.session_state["predictor_header_ascending"]

    filtered = filtered.sort_values(
        sort_column,
        ascending=ascending,
        key=(
            lambda values: (
                values.fillna("").str.casefold()
                if values.name in ("title", "domain", "prediction")
                else values
            )
        ),
    ).reset_index(drop=True)

    # Pagination
    total_pages = (len(filtered) - 1) // PAGE_SIZE + 1

    page = min(
        st.session_state.get("predictor_page", 0),
        total_pages - 1,
    )
    st.session_state["predictor_page"] = page

    start = page * PAGE_SIZE
    page_stories = filtered.iloc[start : start + PAGE_SIZE].copy()

    st.caption(
        f"Showing {start + 1}–{start + len(page_stories)} of "
        f"{len(filtered):,} matching stories ({len(stories):,} total in the last 24h)."
    )

    # Full-width, aligned table with globally sortable headers
    st.markdown(
        """
        <style>
        div[class*="st-key-open_story_"] button {
            justify-content: flex-start;
            text-align: left;
            padding: 0.18rem 0;
            min-height: 1.5rem;
            margin: 0;
            font-weight: 500;
            color: #24221E;
        }

        div[class*="st-key-open_story_"] button:hover {
            color: #B85A36;
        }

        div[class*="st-key-sort_header_"] button {
            justify-content: flex-start;
            padding: 0.25rem 0;
            min-height: 1.5rem;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.4px;
            color: #69645B;
            text-transform: uppercase;
        }

        div[data-testid="stHorizontalBlock"] {
            gap: 0.5rem;
            align-items: center;
        }

        div[data-testid="stVerticalBlock"] {
            gap: 0.3rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    headers = [
        ("Story", "title"),
        ("Domain", "domain"),
        ("Points", "points"),
        ("Model score", "probability"),
        ("Status", "prediction"),
        ("Posted", "created_at_i"),
    ]

    widths = [4.4, 1.45, 0.85, 1.15, 1.35, 1.1]
    header_columns = st.columns(widths, gap="small")

    for column, (label, sort_key) in zip(header_columns, headers):
        with column:
            active = st.session_state["predictor_header_sort"] == sort_key
            arrow = (
                ("↑" if st.session_state["predictor_header_ascending"] else "↓")
                if active
                else "↕"
            )

            if st.button(
                f"{label} {arrow}",
                key=f"sort_header_{sort_key}",
                width="stretch",
                type="tertiary",
            ):
                if active:
                    st.session_state["predictor_header_ascending"] = (
                        not st.session_state["predictor_header_ascending"]
                    )
                else:
                    st.session_state["predictor_header_sort"] = sort_key
                    st.session_state["predictor_header_ascending"] = sort_key in (
                        "title",
                        "domain",
                        "prediction",
                    )

                st.session_state["predictor_page"] = 0
                st.rerun()

    st.markdown(
        "<hr style='margin:0 0 0.15rem 0; border:0; "
        "border-top:1.5px solid rgba(80,75,65,0.28);'>",
        unsafe_allow_html=True,
    )

    total_rows = len(page_stories)
    for row_idx, (_, story) in enumerate(page_stories.iterrows()):
        row_columns = st.columns(widths, gap="small")

        with row_columns[0]:
            story_id = str(story["id"])
            st.button(
                str(story["title"] or "(Untitled story)"),
                key=f"open_story_{story_id}",
                width="stretch",
                type="tertiary",
                on_click=lambda sid=story_id: (
                    st.session_state.update(
                        {
                            "selected_story_id": sid,
                            "predictor_view": "analysis",
                        }
                    )
                ),
            )

        with row_columns[1]:
            domain = html.escape(str(story["domain"]))
            st.markdown(
                f"<div style='color:#69645B;font-size:0.84rem;"
                f"overflow:hidden;text-overflow:ellipsis;white-space:nowrap;'>"
                f"{domain}</div>",
                unsafe_allow_html=True,
            )

        with row_columns[2]:
            st.markdown(
                f"<div style='text-align:center;font-variant-numeric:tabular-nums;"
                f"font-weight:600;color:#24221E;'>{int(story['points']):,}</div>",
                unsafe_allow_html=True,
            )

        with row_columns[3]:
            prob = float(story["probability"])
            bar_pct = max(0, min(100, int(round(prob * 100))))
            bar_color = STATUS_PALETTE.get(
                story["prediction"], STATUS_PALETTE["Not viral"]
            )["accent"]
            st.markdown(
                f"<div style='display:flex;align-items:center;justify-content:center;"
                f"gap:6px;font-variant-numeric:tabular-nums;'>"
                f"<div style='width:42px;height:6px;background:#DCD5C9;"
                f"border-radius:3px;overflow:hidden;'>"
                f"<div style='width:{bar_pct}%;height:100%;background:{bar_color};'>"
                f"</div></div>"
                f"<span style='font-size:0.86rem;font-weight:600;color:#24221E;'>"
                f"{prob:.2f}</span></div>",
                unsafe_allow_html=True,
            )

        with row_columns[4]:
            st.markdown(
                _verdict_badge_html(story["prediction"]),
                unsafe_allow_html=True,
            )

        with row_columns[5]:
            posted = pd.to_datetime(
                story["created_at_i"],
                unit="s",
                utc=True,
            ).strftime("%d %b %Y")
            st.markdown(
                f"<div style='text-align:center;color:#69645B;font-size:0.85rem;"
                f"white-space:nowrap;'>{posted}</div>",
                unsafe_allow_html=True,
            )

        is_last = row_idx == total_rows - 1
        border_rule = (
            "1.5px solid rgba(80,75,65,0.28)"
            if is_last
            else "1px solid rgba(80,75,65,0.13)"
        )
        st.markdown(
            f"<hr style='margin:0; border:0; border-top:{border_rule};'>",
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    previous, page_info, next_page = st.columns([1, 2, 1])

    with previous:
        if st.button(
            "← Previous",
            disabled=page == 0,
            width="stretch",
        ):
            st.session_state["predictor_page"] -= 1
            st.rerun()

    with page_info:
        st.caption(
            f"Page {page + 1} of {total_pages}",
            text_alignment="center",
        )

    with next_page:
        if st.button(
            "Next →",
            disabled=page >= total_pages - 1,
            width="stretch",
        ):
            st.session_state["predictor_page"] += 1
            st.rerun()
