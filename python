import os
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# ---------------------------------------------------------
# 1. PAGE CONFIG & STRUCTURED AI SCHEMA
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Stock & News Signal Tracker",
    page_icon="📈",
    layout="wide",
)

class ArticleRating(BaseModel):
    headline: str
    sentiment_label: str = Field(description="Must be 'Good (Bullish)', 'Bad (Bearish)', or 'Neutral'")
    sentiment_score: float = Field(description="Score from -1.0 (very bad) to +1.0 (very good)")
    expected_impact: str = Field(description="Must be 'Likely Improve', 'Likely Decrease', or 'Minimal / Priced In'")
    confidence: str = Field(description="High, Medium, or Low")
    reasoning: str = Field(description="One concise sentence explaining why this news moves or does not move the stock")

class NewsBatchEvaluation(BaseModel):
    evaluations: list[ArticleRating]


# ---------------------------------------------------------
# 2. MARKET DATA & TECHNICAL INDICATORS (NO BROKERAGE NEEDED)
# ---------------------------------------------------------
@st.cache_data(ttl=300)
def fetch_stock_data(ticker: str, period: str = "6mo") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        return df

    # Flatten MultiIndex columns if returned by yfinance
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Trend Indicators: Simple Moving Averages & RSI
    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    # Volatility Indicators: 20-Day Annualized Volatility & ATR (14)
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Volatility_20d"] = df["Log_Return"].rolling(window=20).std() * np.sqrt(252) * 100

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(window=14).mean()

    # Volume Indicators: 20-Day Average Volume & Relative Volume (RVOL)
    df["Vol_SMA_20"] = df["Volume"].rolling(window=20).mean()
    df["RVOL"] = df["Volume"] / df["Vol_SMA_20"]

    return df


@st.cache_data(ttl=300)
def fetch_ticker_news(ticker: str, max_items: int = 8) -> list[dict]:
    stock = yf.Ticker(ticker)
    raw_news = stock.news or []
    articles = []

    for item in raw_news[:max_items]:
        # Handle both nested ('content') and flat yfinance news structures
        content = item.get("content", item)
        title = content.get("title", "")
        summary = content.get("summary", "") or content.get("description", "")
        provider = (
            content.get("provider", {}).get("displayName")
            if isinstance(content.get("provider"), dict)
            else content.get("publisher", "Market News")
        )
        link = (
            content.get("canonicalUrl", {}).get("url")
            if isinstance(content.get("canonicalUrl"), dict)
            else content.get("link", "")
        )
        pub_date = content.get("pubDate", "")
        if not pub_date and "providerPublishTime" in item:
            pub_date = datetime.fromtimestamp(item["providerPublishTime"]).strftime("%Y-%m-%d %H:%M")

        if title:
            articles.append({
                "title": title,
                "summary": summary[:400],
                "publisher": provider or "News",
                "published": pub_date,
                "link": link,
            })
    return articles


# ---------------------------------------------------------
# 3. NEWS SENTIMENT & IMPACT RATER (GEMINI + FALLBACK)
# ---------------------------------------------------------
def fallback_keyword_rater(articles: list[dict]) -> list[dict]:
    """Offline rule-based fallback if no Gemini API key is entered."""
    bullish_words = {"beat", "surge", "growth", "upgrade", "profit", "record", "partnership", "launch", "buy", "raise", "gain"}
    bearish_words = {"miss", "drop", "lawsuit", "downgrade", "cut", "loss", "recall", "investigation", "fall", "slump", "warn"}

    results = []
    for art in articles:
        text = f"{art['title']} {art['summary']}".lower()
        pos_hits = sum(1 for w in bullish_words if w in text)
        neg_hits = sum(1 for w in bearish_words if w in text)
        raw_score = max(-1.0, min(1.0, (pos_hits - neg_hits) * 0.35))

        if raw_score > 0.15:
            label, impact = "Good (Bullish)", "Likely Improve"
        elif raw_score < -0.15:
            label, impact = "Bad (Bearish)", "Likely Decrease"
        else:
            label, impact = "Neutral", "Minimal / Priced In"

        results.append({
            **art,
            "sentiment_label": label,
            "sentiment_score": round(raw_score, 2),
            "expected_impact": impact,
            "confidence": "Low (Keyword Fallback)",
            "reasoning": "Scored via keyword heuristic; add a Gemini API key in the sidebar for contextual AI analysis.",
        })
    return results


@st.cache_data(ttl=600)
def rate_news_with_gemini(ticker: str, articles: list[dict], api_key: str) -> list[dict]:
    if not articles:
        return []
    if not api_key:
        return fallback_keyword_rater(articles)

    try:
        client = genai.Client(api_key=api_key)
        formatted_articles = "\n".join(
            [f"{i+1}. Title: {a['title']} | Summary: {a['summary']}" for i, a in enumerate(articles)]
        )
        prompt = (
            f"You are an equity research analyst evaluating breaking news for stock ticker {ticker}.\n"
            "For each article below, rate whether the news is Good (Bullish), Bad (Bearish), or Neutral "
            "for the company's stock price, provide a score from -1.0 to +1.0, and predict whether the stock "
            "will 'Likely Improve', 'Likely Decrease', or experience 'Minimal / Priced In' movement upon release.\n\n"
            f"Articles:\n{formatted_articles}"
        )

        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NewsBatchEvaluation,
                temperature=0.1,
            ),
        )
        parsed = NewsBatchEvaluation.model_validate_json(response.text)

        merged = []
        for idx, art in enumerate(articles):
            if idx < len(parsed.evaluations):
                ev = parsed.evaluations[idx]
                merged.append({
                    **art,
                    "sentiment_label": ev.sentiment_label,
                    "sentiment_score": round(ev.sentiment_score, 2),
                    "expected_impact": ev.expected_impact,
                    "confidence": ev.confidence,
                    "reasoning": ev.reasoning,
                })
            else:
                merged.extend(fallback_keyword_rater([art]))
        return merged

    except Exception as e:
        st.warning(f"Gemini API fallback triggered ({e}). Using keyword scoring.")
        return fallback_keyword_rater(articles)


# ---------------------------------------------------------
# 4. COMPOSITE PREDICTION ENGINE (TREND + VOL + VOLUME + NEWS)
# ---------------------------------------------------------
def compute_composite_outlook(df: pd.DataFrame, rated_news: list[dict]) -> dict:
    latest = df.iloc[-1]
    prev = df.iloc[-2]

    score = 0.0
    reasons = []

    # A. Trend Signal (Moving Averages + RSI)
    if pd.notna(latest["SMA_20"]) and pd.notna(latest["SMA_50"]):
        if latest["Close"] > latest["SMA_20"] > latest["SMA_50"]:
            score += 2.0
            reasons.append("Uptrend confirmed: Price is above both 20-day and 50-day moving averages.")
        elif latest["Close"] < latest["SMA_20"] < latest["SMA_50"]:
            score -= 2.0
            reasons.append("Downtrend confirmed: Price is below both 20-day and 50-day moving averages.")
        else:
            reasons.append("Mixed trend: Moving averages are consolidating.")

    rsi = latest["RSI"]
    if pd.notna(rsi):
        if rsi < 32:
            score += 1.0
            reasons.append(f"RSI is oversold ({rsi:.1f}), suggesting potential bounce.")
        elif rsi > 72:
            score -= 1.0
            reasons.append(f"RSI is overbought ({rsi:.1f}), raising pullback risk.")

    # B. Volume Conviction (Relative Volume amplifying price direction)
    rvol = latest["RVOL"] if pd.notna(latest["RVOL"]) else 1.0
    daily_change = (latest["Close"] - prev["Close"]) / prev["Close"]
    if rvol > 1.3:
        if daily_change > 0:
            score += 1.5
            reasons.append(f"High buying volume spike ({rvol:.2f}x 20-day average) backing upward move.")
        else:
            score -= 1.5
            reasons.append(f"High selling volume spike ({rvol:.2f}x 20-day average) pressuring price.")

    # C. News Sentiment Signal
    if rated_news:
        avg_news_score = float(np.mean([n["sentiment_score"] for n in rated_news]))
        score += avg_news_score * 3.0
        reasons.append(f"Aggregate news sentiment score is {avg_news_score:+.2f} across {len(rated_news)} articles.")
    else:
        avg_news_score = 0.0

    # D. Volatility Regime Check
    vol_20d = latest["Volatility_20d"] if pd.notna(latest["Volatility_20d"]) else 0.0
    vol_regime = "High Volatility" if vol_20d > 40 else ("Moderate Volatility" if vol_20d > 20 else "Low Volatility")

    if score >= 2.0:
        outlook = "BULLISH (Likely Improve)"
    elif score <= -2.0:
        outlook = "BEARISH (Likely Decrease)"
    else:
        outlook = "NEUTRAL / SIDEWAYS"

    return {
        "outlook": outlook,
        "composite_score": round(score, 2),
        "volatility_20d": round(vol_20d, 1),
        "vol_regime": vol_regime,
        "rvol": round(rvol, 2),
        "rsi": round(rsi, 1) if pd.notna(rsi) else 0.0,
        "avg_news_score": round(avg_news_score, 2),
        "reasons": reasons,
    }


# ---------------------------------------------------------
# 5. STREAMLIT UI DASHBOARD
# ---------------------------------------------------------
st.title("📈 AI Stock Market, Volatility & News Impact Tracker")
st.caption("Tracks price trends, volume spikes, annualized volatility, and AI-rated news catalysts using public market data.")

with st.sidebar:
    st.header("Configuration")
    watchlist_input = st.text_input("Watchlist Tickers (comma-separated)", value="NVDA, AAPL, TSLA, MSFT")
    tickers = [t.strip().upper() for t in watchlist_input.split(",") if t.strip()]
    selected_ticker = st.selectbox("Select Stock to Inspect", options=tickers or ["AAPL"])
    period = st.selectbox("Historical Window", options=["3mo", "6mo", "1y", "2y"], index=1)
    gemini_key = st.text_input(
        "Gemini API Key (optional for AI news rating)",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Get a free key from Google AI Studio. Without a key, a basic keyword scorer is used.",
    )
    if st.button("Refresh Data"):
        st.cache_data.clear()

df = fetch_stock_data(selected_ticker, period=period)

if df.empty or len(df) < 25:
    st.error(f"Could not retrieve enough market data for '{selected_ticker}'. Check the ticker symbol and try again.")
    st.stop()

articles = fetch_ticker_news(selected_ticker, max_items=8)
rated_news = rate_news_with_gemini(selected_ticker, articles, gemini_key)
signal = compute_composite_outlook(df, rated_news)

# Top KPI Cards
latest_close = float(df["Close"].iloc[-1])
prev_close = float(df["Close"].iloc[-2])
pct_change = ((latest_close - prev_close) / prev_close) * 100

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric(f"{selected_ticker} Price", f"${latest_close:,.2f}", f"{pct_change:+.2f}%")
col2.metric("Model Outlook", signal["outlook"], f"Score: {signal['composite_score']:+.2f}")
col3.metric("20D Volatility", f"{signal['volatility_20d']}%", signal["vol_regime"], delta_color="off")
col4.metric("Relative Volume", f"{signal['rvol']}x", "Above Avg" if signal["rvol"] > 1.2 else "Normal", delta_color="off")
col5.metric("News Sentiment", f"{signal['avg_news_score']:+.2f}", f"{len(rated_news)} Articles Rated", delta_color="off")

# Signal Breakdown Box
with st.expander("Why did the model make this prediction?", expanded=True):
    for r in signal["reasons"]:
        st.write(f"- {r}")

# Price, Moving Averages, Bollinger-style Volatility & Volume Chart
fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28]
)
fig.add_trace(
    go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"
    ),
    row=1, col=1,
)
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], line=dict(color="#2962FF", width=1.5), name="SMA 20"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="#FF6D00", width=1.5), name="SMA 50"), row=1, col=1)

vol_colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)
fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
st.plotly_chart(fig, use_container_width=True)

# News Feed & Ratings Section
st.subheader(f"📰 Latest News & Predicted Price Impact for {selected_ticker}")

if not rated_news:
    st.info("No recent news articles returned for this ticker.")
else:
    for item in rated_news:
        badge = "🟢" if item["sentiment_score"] > 0.15 else ("🔴" if item["sentiment_score"] < -0.15 else "🟡")
        with st.container(border=True):
            top_left, top_right = st.columns([4, 1])
            with top_left:
                title_md = f"**[{item['title']}]({item['link']})**" if item["link"] else f"**{item['title']}**"
                st.markdown(f"{badge} {title_md}")
                st.caption(f"{item['publisher']} • {item['published']}")
            with top_right:
                st.markdown(f"**{item['sentiment_label']}** (`{item['sentiment_score']:+.2f}`)")
                st.markdown(f"Impact: **{item['expected_impact']}**")
            st.write(item["reasoning"])
