"""
Amazon Review Sentiment API
----------------------------
FastAPI backend that exposes three sentiment models over HTTP.
FastAPI docs are actually really good btw — the auto-generated /docs page
saved me a ton of time when testing endpoints manually.

Run with:  uvicorn main:app --reload
"""

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from models.vader_model import VaderSentimentModel
from models.sklearn_model import SklearnSentimentModel
from models.transformer_model import TransformerSentimentModel


# global model instances — initialized once at startup
vader_model: VaderSentimentModel = None
sklearn_model: SklearnSentimentModel = None
transformer_model: TransformerSentimentModel = None

startup_time: float = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global vader_model, sklearn_model, transformer_model, startup_time

    t0 = time.perf_counter()
    print("Loading VADER...")
    vader_model = VaderSentimentModel()

    print("Loading sklearn model...")
    sklearn_model = SklearnSentimentModel()

    # transformer is NOT loaded here — it lazy-loads on first request
    # loading it here would add 10+ seconds to startup which kills HuggingFace Spaces cold starts
    print("Initializing transformer wrapper (lazy load — first request will be slow)...")
    transformer_model = TransformerSentimentModel()

    startup_time = time.perf_counter() - t0
    print(f"Startup complete in {startup_time:.2f}s")

    yield

    # cleanup on shutdown — nothing to do for these models really
    print("Shutting down.")


app = FastAPI(
    title="Amazon Review Sentiment API",
    description="Compare VADER, TF-IDF+LR, and DistilBERT sentiment models on Amazon reviews",
    version="1.0.0",
    lifespan=lifespan,
)

# allow the Streamlit frontend to call this API without CORS errors
# in prod you'd lock this down to your actual frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Request / Response schemas ────────────────────────────────────────────────

class ReviewInput(BaseModel):
    text: str
    model: Literal["vader", "sklearn", "distilbert"] = "distilbert"

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("text field cannot be empty")
        if len(v) > 5000:
            raise ValueError("text is too long — max 5000 characters")
        return v.strip()


class PredictResponse(BaseModel):
    sentiment: str
    confidence: float
    model: str
    inference_ms: float = None


class CompareInput(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("text field cannot be empty")
        if len(v) > 5000:
            raise ValueError("text is too long — max 5000 characters")
        return v.strip()


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Quick liveness check. Also reports which models are warm."""
    return {
        "status": "ok",
        "startup_time_seconds": round(startup_time, 3) if startup_time else None,
        "models": {
            "vader": "ready",
            "sklearn": "ready",
            # transformer loads lazily — tell the client whether it's warm or not
            "distilbert": "ready" if transformer_model.is_loaded() else "cold (first request will be slow)",
        },
    }


@app.post("/predict")
def predict(body: ReviewInput) -> dict:
    """
    Run sentiment analysis on a review using the specified model.

    Returns sentiment label (positive/negative/neutral), confidence score,
    and which model was used.
    """
    try:
        if body.model == "vader":
            result = vader_model.predict(body.text)
        elif body.model == "sklearn":
            result = sklearn_model.predict(body.text)
        elif body.model == "distilbert":
            result = transformer_model.predict(body.text)
        else:
            # pydantic's Literal should catch this first, but just in case
            raise HTTPException(status_code=400, detail=f"Unknown model: {body.model}")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        # transformer model failed to load (missing torch, OOM, etc.)
        raise HTTPException(status_code=503, detail=f"Model unavailable: {str(e)}")
    except Exception as e:
        # don't expose raw exception details in prod — log and return generic message
        print(f"[ERROR] /predict failed: {e}")
        raise HTTPException(status_code=500, detail="Internal error during inference")

    return result


@app.get("/compare")
def compare(text: str) -> dict:
    """
    Run the same text through all three models and return a side-by-side comparison.

    Query param: text (URL-encoded review string)

    This is the most interesting endpoint honestly — seeing where the models disagree
    tells you a lot about their weaknesses.
    """
    if not text or not text.strip():
        raise HTTPException(status_code=422, detail="text query parameter cannot be empty")

    if len(text) > 5000:
        raise HTTPException(status_code=422, detail="text too long — max 5000 characters")

    text = text.strip()
    results = {}
    errors = {}

    # run all three, collect errors separately so one failure doesn't kill the others
    for name, model in [("vader", vader_model), ("sklearn", sklearn_model), ("distilbert", transformer_model)]:
        try:
            results[name] = model.predict(text)
        except RuntimeError as e:
            errors[name] = f"Model unavailable: {str(e)}"
        except Exception as e:
            print(f"[ERROR] /compare — {name} failed: {e}")
            errors[name] = "Inference failed"

    if not results:
        raise HTTPException(status_code=503, detail="All models failed to produce results")

    # figure out if the models agree — this is surfaced in the frontend
    sentiments = [r["sentiment"] for r in results.values()]
    agreement = len(set(sentiments)) == 1

    return {
        "text": text,
        "results": results,
        "errors": errors if errors else None,
        "models_agree": agreement,
        "majority_sentiment": max(set(sentiments), key=sentiments.count),
    }


@app.get("/models/info")
def model_info() -> dict:
    """Return benchmark stats and tradeoff info for all three models."""
    return {
        "vader": vader_model.get_info(),
        "sklearn": sklearn_model.get_info(),
        "distilbert": transformer_model.get_info(),
    }
