"""Sentiment analysis on news articles using VADER."""

from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from prism.core.logging import get_logger
from prism.core.models import NewsItem, SentimentResult

logger = get_logger("analysis.sentiment")

_analyzer = SentimentIntensityAnalyzer()


def analyze_sentiment(articles: list[NewsItem]) -> SentimentResult:
    """Score sentiment for each article and return aggregate results."""
    if not articles:
        return SentimentResult(
            average_score=0.0,
            positive_count=0,
            negative_count=0,
            neutral_count=0,
            total_articles=0,
        )

    scores: list[float] = []
    positive = 0
    negative = 0
    neutral = 0

    for article in articles:
        text = article.title
        if article.summary:
            text += " " + article.summary

        score = _score_text(text)
        article.sentiment_score = score
        scores.append(score)

        if score > 0.05:
            positive += 1
        elif score < -0.05:
            negative += 1
        else:
            neutral += 1

    avg = sum(scores) / len(scores) if scores else 0.0
    logger.info(
        f"Sentiment: avg={avg:.3f}, pos={positive}, neg={negative}, neutral={neutral}"
    )

    return SentimentResult(
        average_score=round(avg, 4),
        positive_count=positive,
        negative_count=negative,
        neutral_count=neutral,
        total_articles=len(articles),
    )


def _score_text(text: str) -> float:
    """Get compound sentiment score for a text string. Returns -1.0 to 1.0."""
    scores = _analyzer.polarity_scores(text)
    return scores["compound"]
