import yfinance as yf
from typing import List, Dict, Any
from datetime import datetime

POSITIVE_KEYWORDS = ['buy', 'growth', 'surge', 'profit', 'gain', 'upbeat', 'bullish', 'record', 'outperform', 'upgrade', 'beat', 'rally']
NEGATIVE_KEYWORDS = ['sell', 'loss', 'drop', 'fall', 'plunge', 'bearish', 'downgrade', 'miss', 'warning', 'slump', 'risk', 'lawsuit', 'decline']

def tag_sentiment(text: str) -> str:
    """Simple rule-based sentiment tagger for financial headlines."""
    text_lower = text.lower()
    pos_score = sum(1 for word in POSITIVE_KEYWORDS if word in text_lower)
    neg_score = sum(1 for word in NEGATIVE_KEYWORDS if word in text_lower)

    if pos_score > neg_score:
        return "Positive"
    elif neg_score > pos_score:
        return "Negative"
    else:
        return "Neutral"

def fetch_ticker_news(ticker_symbol: str, limit: int = 8) -> List[Dict[str, Any]]:
    """
    Fetches news items for a given stock ticker from Yahoo Finance.
    Supports both legacy top-level dict items and modern nested 'content' items.
    Returns list of dicts with title, publisher, link, published time, and sentiment tag.
    Returns [] if no valid news headlines are retrieved.
    """
    symbol = ticker_symbol.strip().upper()
    news_list = []
    try:
        ticker = yf.Ticker(symbol)
        raw_news = ticker.news or []
        for item in raw_news:
            if len(news_list) >= limit:
                break
            
            # Extract content dictionary if present (yfinance format)
            content = item.get("content", {}) if isinstance(item.get("content"), dict) else item

            title = content.get("title") or item.get("title") or ""
            title = title.strip()
            if not title:
                continue

            summary = content.get("summary") or content.get("description") or ""

            # Publisher extraction
            provider = content.get("provider", {})
            if isinstance(provider, dict):
                publisher = provider.get("displayName") or "Yahoo Finance"
            else:
                publisher = str(item.get("publisher", "Yahoo Finance"))

            # Link / URL extraction
            click_url = content.get("clickThroughUrl", {})
            canonical_url = content.get("canonicalUrl", {})
            link = "#"
            if isinstance(click_url, dict) and click_url.get("url"):
                link = click_url["url"]
            elif isinstance(canonical_url, dict) and canonical_url.get("url"):
                link = canonical_url["url"]
            elif item.get("link"):
                link = item["link"]

            # Publication Time extraction
            pub_date = content.get("pubDate")
            pub_time_ts = item.get("providerPublishTime")
            pub_time_str = "Recent"

            if pub_date:
                try:
                    dt = datetime.strptime(str(pub_date).split(".")[0].replace("Z", ""), "%Y-%m-%dT%H:%M:%S")
                    pub_time_str = dt.strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pub_time_str = str(pub_date)[:16]
            elif pub_time_ts:
                try:
                    pub_time_str = datetime.fromtimestamp(pub_time_ts).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pass

            sentiment = tag_sentiment(f"{title} {summary}")

            news_list.append({
                "title": title,
                "publisher": publisher,
                "link": link,
                "published": pub_time_str,
                "sentiment": sentiment,
                "summary": summary[:150] + "..." if len(summary) > 150 else summary
            })
    except Exception as e:
        print(f"[Warning] Failed to fetch news for {symbol}: {e}")

    return news_list
