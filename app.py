"""
Streamlit frontend for the Amazon Review Sentiment Analyzer.
Talks to the FastAPI backend at localhost:8000 (or wherever API_URL points).

Run with:  streamlit run app.py
"""

import os
import requests
import streamlit as st

# TODO: make this configurable via env var for deployment
API_URL = os.getenv("API_URL", "http://localhost:8000")

SENTIMENT_COLORS = {
    "positive": "#22c55e",   # green
    "negative": "#ef4444",   # red
    "neutral": "#f59e0b",    # amber — yellow felt too harsh
}

SENTIMENT_EMOJI = {
    "positive": "😊",
    "negative": "😠",
    "neutral": "😐",
}

EXAMPLE_REVIEWS = [
    {
        "label": "Glowing 5-star",
        "text": "Absolutely love this product! It arrived two days early and the quality is outstanding. "
                "I've already recommended it to three friends. Will definitely buy again.",
    },
    {
        "label": "Sarcastic/tricky",
        "text": "Oh great, another product that breaks after a week. Really impressed by the zero quality control.",
    },
    {
        "label": "Mixed review",
        "text": "The build quality is good and it looks nice, but the battery life is disappointing "
                "and customer support took forever to respond. Hard to say whether I'd recommend it.",
    },
    {
        "label": "Short negative",
        "text": "Garbage. Don't waste your money.",
    },
    {
        "label": "Nuanced positive",
        "text": "Not perfect by any means — the instructions are a bit confusing and setup took longer "
                "than expected. But once it's running it works really well. Happy with it overall.",
    },
]


def call_predict(text: str, model: str) -> dict:
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json={"text": text, "model": model},
            timeout=30,  # distilbert on CPU can be slow
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the API. Make sure `uvicorn main:app --reload` is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("Request timed out — DistilBERT on CPU can be slow on first load. Try again.")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"API error: {detail}")
        return None


def call_compare(text: str) -> dict:
    try:
        resp = requests.get(
            f"{API_URL}/compare",
            params={"text": text},
            timeout=60,  # three models including transformer = can take a while
        )
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Can't reach the API. Make sure `uvicorn main:app --reload` is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("Compare timed out. Distilbert first load is slow — wait a moment and retry.")
        return None
    except requests.exceptions.HTTPError as e:
        detail = e.response.json().get("detail", str(e))
        st.error(f"API error: {detail}")
        return None


def render_sentiment_badge(sentiment: str, confidence: float):
    color = SENTIMENT_COLORS.get(sentiment, "#6b7280")
    emoji = SENTIMENT_EMOJI.get(sentiment, "")
    st.markdown(
        f"""
        <div style="
            display: inline-block;
            background-color: {color};
            color: white;
            padding: 8px 20px;
            border-radius: 20px;
            font-size: 1.2rem;
            font-weight: bold;
            margin-bottom: 8px;
        ">
            {emoji} {sentiment.upper()}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(confidence, text=f"Confidence: {confidence:.1%}")


def render_compare_table(data: dict):
    import pandas as pd

    results = data.get("results", {})
    errors = data.get("errors") or {}

    MODEL_DISPLAY = {
        "vader": "VADER",
        "sklearn": "TF-IDF + LR",
        "distilbert": "DistilBERT",
    }

    rows = []
    for model_key in ["vader", "sklearn", "distilbert"]:
        if model_key in errors:
            rows.append({
                "Model": MODEL_DISPLAY[model_key],
                "Sentiment": "ERROR",
                "Confidence": "—",
                "Inference (ms)": "—",
            })
        elif model_key in results:
            r = results[model_key]
            rows.append({
                "Model": MODEL_DISPLAY[model_key],
                "Sentiment": r["sentiment"].capitalize(),
                "Confidence": f"{r['confidence']:.1%}",
                "Inference (ms)": f"{r.get('inference_ms', '—')}",
            })

    df = pd.DataFrame(rows)

    # color the sentiment column — a bit hacky with pandas styler but it works
    def color_sentiment(val):
        val_lower = val.lower()
        if val_lower == "positive":
            return "background-color: #dcfce7; color: #166534"
        elif val_lower == "negative":
            return "background-color: #fee2e2; color: #991b1b"
        elif val_lower == "neutral":
            return "background-color: #fef3c7; color: #92400e"
        return ""

    styled = df.style.map(color_sentiment, subset=["Sentiment"])
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # agreement banner
    if data.get("models_agree"):
        st.success(f"All models agree: **{data['majority_sentiment']}**")
    else:
        majority = data.get("majority_sentiment", "")
        st.warning(f"Models disagree. Majority sentiment: **{majority}** — see table above for details.")


# ── Page layout ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Amazon Review Sentiment",
    page_icon="🛒",
    layout="centered",
)

st.title("🛒 Amazon Review Sentiment Analyzer")
st.caption("Compare three sentiment models on Amazon product reviews")

# sidebar — model info
with st.sidebar:
    st.header("Model Info")
    st.markdown("""
| Model | F1 Score | Speed |
|-------|----------|-------|
| VADER | 0.710 | ~2ms |
| TF-IDF + LR | 0.847 | ~12ms |
| DistilBERT | 0.893 | ~340ms |
""")
    st.info("DistilBERT is slow on first request while the model loads into memory (~10s). Subsequent requests are faster.")
    st.markdown("---")
    st.markdown("**API:** `localhost:8000`")
    st.markdown("[View API Docs](http://localhost:8000/docs)")

# main input area
st.subheader("Enter a review")

review_text = st.text_area(
    label="Review text",
    placeholder="Paste an Amazon review here...",
    height=150,
    label_visibility="collapsed",
)

col1, col2 = st.columns([2, 1])
with col1:
    model_choice = st.selectbox(
        "Model",
        options=["Compare All", "DistilBERT", "TF-IDF + LR", "VADER"],
        index=0,
    )
with col2:
    analyze_btn = st.button("Analyze", type="primary", use_container_width=True)

MODEL_KEY_MAP = {
    "VADER": "vader",
    "TF-IDF + LR": "sklearn",
    "DistilBERT": "distilbert",
}

if analyze_btn:
    if not review_text or not review_text.strip():
        st.warning("Please enter a review first.")
    else:
        if model_choice == "Compare All":
            with st.spinner("Running all three models... (first run may take ~10s for DistilBERT)"):
                result = call_compare(review_text.strip())

            if result:
                st.subheader("Model Comparison")
                render_compare_table(result)

                # show raw scores in an expander for the curious
                with st.expander("Raw API response"):
                    st.json(result)
        else:
            model_key = MODEL_KEY_MAP[model_choice]
            with st.spinner(f"Running {model_choice}..."):
                result = call_predict(review_text.strip(), model_key)

            if result:
                st.subheader("Result")
                render_sentiment_badge(result["sentiment"], result["confidence"])

                if "inference_ms" in result:
                    st.caption(f"Inference time: {result['inference_ms']} ms")

                with st.expander("Raw API response"):
                    st.json(result)

# example reviews section
st.markdown("---")
st.subheader("Try an example")
st.caption("Click any example to load it into the text area above.")

for example in EXAMPLE_REVIEWS:
    if st.button(f"📋 {example['label']}", key=example["label"]):
        # Streamlit doesn't support programmatically setting a text_area value
        # without re-rendering, so we use session state and rerun
        st.session_state["loaded_example"] = example["text"]
        st.rerun()

# handle loaded example from session state
if "loaded_example" in st.session_state and not review_text:
    review_text = st.session_state.pop("loaded_example")
    # this doesn't actually update the widget — known Streamlit limitation
    # the user sees the text displayed below as a preview instead
    st.info("Example loaded! Paste the text below into the text area above:")
    st.code(review_text)
