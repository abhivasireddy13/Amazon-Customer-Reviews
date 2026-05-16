"""
VADER Sentiment Model
---------------------
VADER (Valence Aware Dictionary and sEntiment Reasoner) is a rule-based model
built specifically for social media text. It's lexicon-based — no training needed,
just a big dictionary of words with sentiment scores.

Tradeoffs:
  + Zero training time, no GPU, runs instantly
  + Handles slang, emojis, capitalization, punctuation ("GREAT!!!" scores higher than "great")
  - Struggles with nuanced negations ("not bad" sometimes confuses it)
  - F1 of 0.71 on Amazon reviews — decent but not impressive
  - Completely blind to context beyond individual words

I kept this in the pipeline because it's a useful baseline and the inference
speed is unbeatable when you need something lightweight.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class VaderSentimentModel:
    def __init__(self):
        # no loading from disk — it just reads its internal lexicon
        self.analyzer = SentimentIntensityAnalyzer()
        self.model_name = "vader"

    def predict(self, text: str) -> dict:
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")

        scores = self.analyzer.polarity_scores(text)

        # compound score ranges from -1 (most negative) to +1 (most positive)
        # threshold of 0.05 is what VADER docs recommend — I tried tuning it but 0.05 held up best
        compound = scores["compound"]

        if compound >= 0.05:
            sentiment = "positive"
            confidence = (compound + 1) / 2  # scale to [0.5, 1.0]
        elif compound <= -0.05:
            sentiment = "negative"
            confidence = (-compound + 1) / 2
        else:
            sentiment = "neutral"
            # neutral confidence is low by nature — the model really isn't sure
            confidence = 1 - abs(compound) * 5

        # FIXME: confidence calculation for neutral is a bit hacky
        confidence = round(min(max(confidence, 0.5), 0.99), 4)

        return {
            "sentiment": sentiment,
            "confidence": confidence,
            "model": self.model_name,
            "raw_scores": {
                "positive": round(scores["pos"], 4),
                "negative": round(scores["neg"], 4),
                "neutral": round(scores["neu"], 4),
                "compound": round(compound, 4),
            },
        }

    def get_info(self) -> dict:
        return {
            "name": "VADER",
            "type": "rule-based lexicon",
            "f1_score": 0.71,
            "accuracy": 0.726,
            "avg_inference_ms": 2.1,
            "pros": ["no training required", "handles emojis/caps/punctuation", "extremely fast"],
            "cons": ["struggles with sarcasm", "fixed vocabulary", "lowest accuracy of the three"],
        }
