"""
Trend Researcher — Real-time trending topic research agent
Aggregates data from Reddit, Hacker News, and NewsAPI with engagement metrics,
then uses Claude to synthesize insights.
"""

import os
import json
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import anthropic
import praw
import requests

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)

# ── Config ──────────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-20250514"

REDDIT_CLIENT_ID = os.environ.get("REDDIT_CLIENT_ID", "")
REDDIT_CLIENT_SECRET = os.environ.get("REDDIT_CLIENT_SECRET", "")
REDDIT_USER_AGENT = os.environ.get("REDDIT_USER_AGENT", "TrendResearcher/1.0")

NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")


# ── Data Fetchers ───────────────────────────────────────────────────────────

def fetch_reddit(topic, limit=25):
    """Fetch trending Reddit posts by topic with engagement data."""
    if not REDDIT_CLIENT_ID or not REDDIT_CLIENT_SECRET:
        return {"source": "reddit", "error": "Reddit API not configured", "items": []}

    try:
        reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT,
        )
        items = []
        for post in reddit.subreddit("all").search(topic, sort="hot", time_filter="week", limit=limit):
            items.append({
                "title": post.title,
                "subreddit": post.subreddit.display_name,
                "score": post.score,
                "upvote_ratio": post.upvote_ratio,
                "comments": post.num_comments,
                "url": post.url,
                "permalink": f"https://reddit.com{post.permalink}",
                "created": datetime.fromtimestamp(post.created_utc).isoformat(),
                "author": str(post.author) if post.author else "[deleted]",
                "selftext": (post.selftext[:300] + "...") if len(post.selftext) > 300 else post.selftext,
            })
        items.sort(key=lambda x: x["score"], reverse=True)
        return {"source": "reddit", "items": items, "count": len(items)}
    except Exception as e:
        logging.error(f"Reddit error: {e}")
        return {"source": "reddit", "error": str(e), "items": []}


def fetch_hackernews(topic, limit=20):
    """Fetch Hacker News stories matching topic via Algolia API."""
    try:
        resp = requests.get(
            "https://hn.algolia.com/api/v1/search",
            params={"query": topic, "tags": "story", "hitsPerPage": limit},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        items = []
        for hit in data.get("hits", []):
            items.append({
                "title": hit.get("title", ""),
                "url": hit.get("url", ""),
                "permalink": f"https://news.ycombinator.com/item?id={hit.get('objectID', '')}",
                "points": hit.get("points", 0),
                "comments": hit.get("num_comments", 0),
                "author": hit.get("author", ""),
                "created": hit.get("created_at", ""),
            })
        items.sort(key=lambda x: x["points"] or 0, reverse=True)
        return {"source": "hackernews", "items": items, "count": len(items)}
    except Exception as e:
        logging.error(f"HN error: {e}")
        return {"source": "hackernews", "error": str(e), "items": []}


def fetch_news(topic, limit=20):
    """Fetch news articles from NewsAPI sorted by popularity."""
    if not NEWS_API_KEY:
        return {"source": "news", "error": "NewsAPI not configured", "items": []}

    try:
        resp = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": topic,
                "sortBy": "popularity",
                "pageSize": limit,
                "language": "en",
            },
            headers={"X-Api-Key": NEWS_API_KEY},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        items = []
        for article in data.get("articles", []):
            items.append({
                "title": article.get("title", ""),
                "description": article.get("description", ""),
                "url": article.get("url", ""),
                "source_name": article.get("source", {}).get("name", ""),
                "author": article.get("author", ""),
                "published": article.get("publishedAt", ""),
                "image_url": article.get("urlToImage", ""),
            })
        return {"source": "news", "items": items, "count": len(items)}
    except Exception as e:
        logging.error(f"NewsAPI error: {e}")
        return {"source": "news", "error": str(e), "items": []}


# ── Claude Synthesis ────────────────────────────────────────────────────────

SYNTHESIS_PROMPT = """You are a professional research analyst. Given raw data from Reddit, Hacker News, and news sources about a topic, produce a concise trend briefing.

Output format (use markdown):

# Trend Briefing: [Topic]

## Key Takeaways
- 3-5 bullet points summarizing the most important findings

## Trending Narratives
Identify 2-4 distinct narratives or angles the conversation is taking. For each:
- **Narrative name** — brief description with specific examples from the data

## Engagement Hotspots
- Which posts/articles are getting the most traction and why
- Note any viral content or unusually high engagement

## Sentiment Overview
- Overall sentiment (positive/negative/mixed/neutral)
- Any notable disagreements or controversies

## Sources Summary
- Reddit: [X posts analyzed, top subreddits]
- Hacker News: [X stories, engagement range]
- News: [X articles, key outlets]

RULES:
1. Be specific — cite actual post titles, scores, and sources.
2. Focus on what's trending NOW, not background knowledge.
3. Highlight anything surprising or counter-narrative.
4. Keep it concise and actionable."""


def synthesize(topic, reddit_data, hn_data, news_data):
    """Use Claude to synthesize research data into a trend briefing."""
    if not ANTHROPIC_API_KEY:
        return None, "ANTHROPIC_API_KEY not configured"

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        user_content = f"""Research topic: "{topic}"

Reddit data ({reddit_data.get('count', 0)} posts):
{json.dumps(reddit_data.get('items', [])[:15], indent=2)}

Hacker News data ({hn_data.get('count', 0)} stories):
{json.dumps(hn_data.get('items', [])[:15], indent=2)}

News articles ({news_data.get('count', 0)} articles):
{json.dumps(news_data.get('items', [])[:15], indent=2)}

Produce the trend briefing."""

        message = client.messages.create(
            model=MODEL, max_tokens=4096, system=SYNTHESIS_PROMPT,
            messages=[{"role": "user", "content": user_content}],
        )
        text = "".join(b.text for b in message.content if hasattr(b, "text"))
        return text, None
    except Exception as e:
        logging.error(f"Claude error: {e}")
        return None, str(e)


# ── Routes ──────────────────────────────────────────────────────────────────

@app.route("/")
def serve_frontend():
    return send_from_directory(".", "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "sources": {
            "reddit": bool(REDDIT_CLIENT_ID),
            "newsapi": bool(NEWS_API_KEY),
            "hackernews": True,
            "claude": bool(ANTHROPIC_API_KEY),
        }
    })


@app.route("/research", methods=["POST"])
def research():
    data = request.get_json()
    if not data or not data.get("topic"):
        return jsonify({"error": "No topic provided."}), 400

    topic = data["topic"].strip()
    if len(topic) > 200:
        return jsonify({"error": "Topic too long (max 200 chars)."}), 400

    logging.info(f"Researching: {topic}")

    # Fetch from all sources in parallel
    with ThreadPoolExecutor(max_workers=3) as executor:
        reddit_future = executor.submit(fetch_reddit, topic)
        hn_future = executor.submit(fetch_hackernews, topic)
        news_future = executor.submit(fetch_news, topic)

    reddit_data = reddit_future.result()
    hn_data = hn_future.result()
    news_data = news_future.result()

    # Synthesize with Claude
    briefing, synth_error = synthesize(topic, reddit_data, hn_data, news_data)

    return jsonify({
        "topic": topic,
        "timestamp": datetime.now().isoformat(),
        "reddit": reddit_data,
        "hackernews": hn_data,
        "news": news_data,
        "briefing": briefing,
        "briefing_error": synth_error,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
