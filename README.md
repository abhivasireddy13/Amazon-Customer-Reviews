---
title: Amazon Review Sentiment Analyzer
emoji: 🛒
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.40.2
app_file: app.py
pinned: false
license: mit
---

# Amazon Review Sentiment Analyzer

A FastAPI + Streamlit app that compares three sentiment models on Amazon product reviews — VADER, TF-IDF + Logistic Regression, and DistilBERT.

## Why I built this

I started with VADER because it was dead simple to set up and I just wanted something working fast. No training, no GPU, just install the package and call `.polarity_scores()`. It worked okay but the accuracy on Amazon reviews was underwhelming — a lot of sarcastic reviews tripped it up completely.

From there I trained a TF-IDF + Logistic Regression model on a subset of the Amazon product reviews dataset. That jumped the F1 from 0.71 to 0.847, which felt significant. Then I got curious about how much better a transformer could do, so I fine-tuned DistilBERT (specifically `distilbert-base-uncased-finetuned-sst-2-english`) on the same data. The accuracy jump was real — F1 of 0.893 — though the inference time trade-off on CPU is painful.

The project turned into a proper API + frontend because I wanted to show more than just a notebook. Anyone can run a Jupyter cell. Building something with a REST API, a frontend, and real deployment is more representative of what the work actually looks like.

---

## Model Comparison

| Model | Accuracy | F1 Score | Avg Inference | Pros | Cons |
|-------|----------|----------|---------------|------|------|
| VADER | 72.6% | 0.710 | ~2ms | No training needed, handles emojis/caps | Lowest accuracy, rule-based, misses sarcasm |
| TF-IDF + LR | 85.1% | 0.847 | ~12ms | Fast, interpretable, no GPU | Ignores word order, needs labeled data |
| DistilBERT | 89.7% | 0.893 | ~342ms | Best accuracy, understands context | Slow on CPU, 250MB model size |

---

## Architecture

```
┌─────────────────────────────────┐
│         User (Browser)          │
└───────────────┬─────────────────┘
                │ HTTP
                ▼
┌─────────────────────────────────┐
│     Streamlit Frontend          │
│           app.py                │
│  - text input                   │
│  - model selector               │
│  - results display              │
└───────────────┬─────────────────┘
                │ REST API calls
                ▼
┌─────────────────────────────────┐
│      FastAPI Backend            │
│           main.py               │
│  POST /predict                  │
│  GET  /compare                  │
│  GET  /health                   │
│  GET  /models/info              │
└──────┬────────┬────────┬────────┘
       │        │        │
       ▼        ▼        ▼
  ┌─────────┐ ┌──────────┐ ┌────────────────┐
  │  VADER  │ │ TF-IDF   │ │  DistilBERT    │
  │ (lexicon│ │ + LR     │ │ (HuggingFace)  │
  │  based) │ │ .pkl file│ │  lazy loaded   │
  └─────────┘ └──────────┘ └────────────────┘
```

---

## How to Run Locally

**1. Clone and install**

```bash
git clone https://github.com/abhivasireddy13/Amazon-Customer-Reviews
cd Amazon-Customer-Reviews

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

**2. Start the FastAPI backend**

```bash
uvicorn main:app --reload
```

The API will be at `http://localhost:8000`. The auto-generated API docs are at `http://localhost:8000/docs`.

**3. Start the Streamlit frontend** (in a second terminal)

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

**Note on DistilBERT:** First request will take ~10 seconds while the model downloads and loads into memory (~250MB). Subsequent requests are faster.

---

## How to Deploy to HuggingFace Spaces

HuggingFace Spaces can host Streamlit apps for free. The metadata block at the top of this README is the Spaces config.

**Steps:**

1. Create a Space at [huggingface.co/new-space](https://huggingface.co/new-space), choose "Streamlit" as the SDK.

2. Push this repo to the Space:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/amazon-sentiment
git push space main
```

3. Spaces runs `app.py` automatically based on the `app_file` in the metadata.

**Important:** For Spaces deployment, the Streamlit app needs to talk to the API. You have two options:
- **Option A (simple):** Move the model inference directly into `app.py` and skip the FastAPI layer. Easier for Spaces.
- **Option B (proper):** Deploy the FastAPI backend separately (Railway, Render, etc.) and set the `API_URL` env var in your Space's settings.

The `API_URL` env var in `app.py` defaults to `localhost:8000` but reads from environment so you can override it in Spaces without changing code.

---

## Results That Surprised Me

**1. VADER handled caps and punctuation way better than I expected.**
`"THIS IS AMAZING!!!"` vs `"this is amazing"` — VADER gives meaningfully different scores. The sklearn and distilbert models completely ignore that signal because TF-IDF lowercases everything and transformers tokenize case away.

**2. Sarcasm breaks all three models, not just VADER.**
I tested `"Oh great, another product that breaks after a week"` and all three called it positive. DistilBERT got it right more often than the others, but it still failed on subtler cases. Sarcasm detection is genuinely hard.

**3. The sklearn model's F1 of 0.847 is honestly impressive for how simple it is.**
I expected it to be mediocre — bag-of-words feels so dated. But TF-IDF with bigrams on Amazon reviews is genuinely competitive. The bigrams (`not good`, `does not`, `wouldn't recommend`) do a lot of work.

**4. DistilBERT on CPU is slower than I thought it would be.**
~340ms average. On short reviews (5-10 words) that feels inexcusably slow when VADER takes 2ms and gets you to 71% F1. For a production system with strict latency requirements I'd think hard before using a transformer.

**5. The models disagreed on more reviews than I expected.**
Running the `/compare` endpoint on 200 test reviews, all three agreed on only ~68% of them. That's a lot of ambiguous reviews — which makes sense given how many Amazon reviews are lukewarm mixed opinions rather than clear positive or negative.

---

## Known Issues

- **No neutral class in DistilBERT:** The SST-2 fine-tuned model only has positive/negative classes. Neutral is inferred by thresholding low-confidence predictions, which is a bit of a hack.
- **Pickle version sensitivity:** The sklearn `.pkl` file may break if you upgrade scikit-learn across major versions. If predict fails with a pickle error, delete `artifacts/sklearn_model.pkl` and restart — it'll retrain from the fallback data.
- **DistilBERT cold start:** First request takes ~10 seconds. There's no preloading on the Spaces free tier because it would time out before the first request comes in.
- **No auth on the API:** Fine for a demo, needs an API key or rate limiting before any real deployment.
- **Streamlit example loader UX:** Clicking an example review doesn't automatically populate the text area (Streamlit limitation). It shows the text below the button instead — you have to copy-paste it manually. Not ideal.
