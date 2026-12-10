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
# 1. PAGE CONFIG & STRUCTURED AI SCHEMAS
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Whole-Market Stock Scanner",
    page_icon="📈",
    layout="wide",
)

class ArticleRating(BaseModel):
    headline: str
    catalyst_type: str = Field(
        description="Must be one of: 'Earnings/Guidance', 'Analyst Upgrade/Downgrade', 'Product/Deal', 'Legal/Regulatory', or 'Market/Sector Noise'"
    )
    is_duplicate_story: bool = Field(
        description="True if this article repeats the exact same news event as an earlier article in the list"
    )
    sentiment_label: str = Field(description="Must be 'Good (Bullish)', 'Bad (Bearish)', or 'Neutral'")
    sentiment_score: float = Field(description="Score from -1.0 (very bad) to +1.0 (very good)")
    expected_impact: str = Field(description="Must be 'Likely Improve', 'Likely Decrease', or 'Minimal / Priced In'")
    reasoning: str = Field(description="One concise sentence explaining the catalyst and price impact")

class NewsBatchEvaluation(BaseModel):
    evaluations: list[ArticleRating]


# ---------------------------------------------------------
# 2. WHOLE-MARKET DISCOVERY FEEDS (STAGE 1 FUNNEL)
# ---------------------------------------------------------
@st.cache_data(ttl=900)
def get_live_market_movers(max_tickers: int = 25) -> list[str]:
    """Pulls live Most Active & Top Gaining US stocks without typing tickers."""
    discovered = []
    # Try yfinance built-in screeners first (available in yfinance >= 0.2.50)
    for screener_name in ["most_actives", "day_gainers"]:
        try:
            res = yf.screen(screener_name, count=20)
            quotes = res.get("quotes", []) if isinstance(res, dict) else []
            for q in quotes:
                sym = q.get("symbol", "")
                if sym and sym.isalpha() and len(sym) <= 5 and sym not in discovered:
                    discovered.append(sym)
        except Exception:
            pass

    # Fallback: scrape Yahoo Finance Most Active table if yf.screen is unavailable
    if not discovered:
        try:
            tables = pd.read_html("https://finance.yahoo.com/markets/stocks/most-active/")
            if tables and "Symbol" in tables[0].columns:
                for sym in tables[0]["Symbol"].dropna().tolist():
                    sym = str(sym).strip()
                    if sym.isalpha() and len(sym) <= 5 and sym not in discovered:
                        discovered.append(sym)
        except Exception:
            pass

    # Ultimate backup broad-market liquid leaders
    if not discovered:
        discovered = [
            "NVDA", "TSLA", "AAPL", "AMD", "PLTR", "SOFI", "AMZN", "META", "MSFT", "GOOGL",
            "INTC", "F", "BAC", "NIO", "RIVN", "MARA", "COIN", "HOOD", "SMCI", "NFLX",
            "UBER", "DIS", "PYPL", "SNAP", "AAL"
        ]
    return discovered[:max_tickers]


@st.cache_data(ttl=86400)
def get_sp500_tickers() -> list[str]:
    """Fetches the full ~500 S&P 500 companies from Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        symbols = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        return [s.strip() for s in symbols if isinstance(s, str)]
    except Exception:
        return ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "JPM", "V", "UNH", "XOM", "WMT"]


# ---------------------------------------------------------
# 3. MARKET DATA & TECHNICAL ENGINE
# ---------------------------------------------------------
@st.cache_data(ttl=300)
def fetch_stock_data(ticker: str, period: str = "6mo") -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df["SMA_20"] = df["Close"].rolling(window=20).mean()
    df["SMA_50"] = df["Close"].rolling(window=50).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0).rolling(window=14).mean()
    loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Volatility_20d"] = df["Log_Return"].rolling(window=20).std() * np.sqrt(252) * 100

    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df["ATR_14"] = true_range.rolling(window=14).mean()

    df["Vol_SMA_20"] = df["Volume"].rolling(window=20).mean()
    df["RVOL"] = df["Volume"] / df["Vol_SMA_20"]

    return df


@st.cache_data(ttl=300)
def fetch_ticker_news(ticker: str, max_items: int = 6) -> list[dict]:
    try:
        stock = yf.Ticker(ticker)
        raw_news = stock.news or []
    except Exception:
        return []

    articles = []
    for item in raw_news[:max_items]:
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
# 4. SMARTER AI CATALYST & DUPLICATE-AWARE RATER
# ---------------------------------------------------------
def fallback_keyword_rater(articles: list[dict]) -> list[dict]:
    bullish_words = {"beat", "surge", "growth", "upgrade", "profit", "record", "partnership", "launch", "buy", "raise", "gain"}
    bearish_words = {"miss", "drop", "lawsuit", "downgrade", "cut", "loss", "recall", "investigation", "fall", "slump", "warn"}

    seen_prefixes = set()
    results = []
    for art in articles:
        text = f"{art['title']} {art['summary']}".lower()
        prefix = " ".join(art["title"].lower().split()[:5])
        is_dup = prefix in seen_prefixes
        seen_prefixes.add(prefix)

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
            "catalyst_type": "Market/Sector Noise",
            "is_duplicate_story": is_dup,
            "sentiment_label": label,
            "sentiment_score": round(raw_score, 2),
            "expected_impact": impact,
            "reasoning": "Scored via keyword heuristic; add a Gemini API key in the sidebar for full catalyst intelligence.",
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
            f"You are a senior equity research analyst evaluating breaking news for {ticker}.\n"
            "Analyze the numbered articles below:\n"
            "1. Classify each article's catalyst_type ('Earnings/Guidance', 'Analyst Upgrade/Downgrade', "
            "'Product/Deal', 'Legal/Regulatory', or 'Market/Sector Noise').\n"
            "2. Set is_duplicate_story=True if an article merely repeats the exact same news event covered by an earlier article in the list.\n"
            "3. Rate whether it is Good (Bullish), Bad (Bearish), or Neutral (-1.0 to +1.0) and predict its short-term impact.\n\n"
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
                    "catalyst_type": ev.catalyst_type,
                    "is_duplicate_story": ev.is_duplicate_story,
                    "sentiment_label": ev.sentiment_label,
                    "sentiment_score": round(ev.sentiment_score, 2),
                    "expected_impact": ev.expected_impact,
                    "reasoning": ev.reasoning,
                })
            else:
                merged.extend(fallback_keyword_rater([art]))
        return merged

    except Exception as e:
        st.warning(f"Gemini API fallback triggered ({e}). Using keyword scoring.")
        return fallback_keyword_rater(articles)


# ---------------------------------------------------------
# 5. COMPOSITE SIGNAL & PRICE-RANGE RECOMMENDATION ENGINE
# ---------------------------------------------------------
def compute_composite_outlook(df: pd.DataFrame, rated_news: list[dict]) -> dict:
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    price = float(latest["Close"])
    atr = float(latest["ATR_14"]) if pd.notna(latest["ATR_14"]) else price * 0.02

    score = 0.0
    reasons = []

    if pd.notna(latest["SMA_20"]) and pd.notna(latest["SMA_50"]):
        if price > latest["SMA_20"] > latest["SMA_50"]:
            score += 2.0
            reasons.append("Strong uptrend: Price sits above both 20-day and 50-day moving averages.")
        elif price < latest["SMA_20"] < latest["SMA_50"]:
            score -= 2.0
            reasons.append("Downtrend: Price is trading below both 20-day and 50-day moving averages.")
        else:
            reasons.append("Consolidating trend: Moving averages are mixed.")

    rsi = float(latest["RSI"]) if pd.notna(latest["RSI"]) else 50.0
    if rsi < 32:
        score += 1.0
        reasons.append(f"RSI is oversold ({rsi:.1f}), signaling potential rebound.")
    elif rsi > 72:
        score -= 1.0
        reasons.append(f"RSI is overbought ({rsi:.1f}), warning of near-term pullback risk.")

    rvol = float(latest["RVOL"]) if pd.notna(latest["RVOL"]) else 1.0
    daily_change = (price - float(prev["Close"])) / float(prev["Close"])
    if rvol > 1.3:
        if daily_change > 0:
            score += 1.5
            reasons.append(f"High buying volume surge ({rvol:.2f}x 20-day avg) confirming upward move.")
        else:
            score -= 1.5
            reasons.append(f"High selling volume spike ({rvol:.2f}x 20-day avg) pressuring price.")

    if rated_news:
        weighted_scores = []
        for n in rated_news:
            weight = 0.25 if n.get("is_duplicate_story") else 1.0
            if n.get("catalyst_type") in {"Earnings/Guidance", "Analyst Upgrade/Downgrade", "Product/Deal", "Legal/Regulatory"}:
                weight *= 1.25
            weighted_scores.append(n["sentiment_score"] * weight)
        avg_news_score = float(np.clip(np.mean(weighted_scores), -1.0, 1.0))
        score += avg_news_score * 3.0
        unique_count = sum(1 for n in rated_news if not n.get("is_duplicate_story"))
        reasons.append(f"Catalyst-weighted news score is {avg_news_score:+.2f} ({unique_count} unique stories).")
    else:
        avg_news_score = 0.0

    vol_20d = float(latest["Volatility_20d"]) if pd.notna(latest["Volatility_20d"]) else 0.0
    vol_regime = "High" if vol_20d > 40 else ("Moderate" if vol_20d > 20 else "Low")

    if score >= 2.5:
        recommendation = "STRONG BUY SETUP"
        direction = "Bullish"
        entry_zone = f"${price - 0.3 * atr:,.2f} – ${price:,.2f}"
        stop_loss = f"${price - 1.5 * atr:,.2f}"
        target_price = f"${price + 2.5 * atr:,.2f}"
    elif score >= 1.2:
        recommendation = "ACCUMULATE / WATCH"
        direction = "Bullish"
        entry_zone = f"${price - 0.5 * atr:,.2f} – ${price:,.2f}"
        stop_loss = f"${price - 1.5 * atr:,.2f}"
        target_price = f"${price + 2.0 * atr:,.2f}"
    elif score <= -2.0:
        recommendation = "AVOID / BEARISH"
        direction = "Bearish"
        entry_zone = "Wait for reversal"
        stop_loss = "N/A"
        target_price = f"Downside risk to ${price - 2.0 * atr:,.2f}"
    else:
        recommendation = "HOLD / NEUTRAL"
        direction = "Neutral"
        entry_zone = "Range-bound"
        stop_loss = f"${price - 1.5 * atr:,.2f}"
        target_price = f"${price + 1.5 * atr:,.2f}"

    return {
        "price": round(price, 2),
        "pct_change": round(daily_change * 100, 2),
        "recommendation": recommendation,
        "direction": direction,
        "composite_score": round(score, 2),
        "volatility_20d": round(vol_20d, 1),
        "vol_regime": vol_regime,
        "rvol": round(rvol, 2),
        "rsi": round(rsi, 1),
        "avg_news_score": round(avg_news_score, 2),
        "entry_zone": entry_zone,
        "stop_loss": stop_loss,
        "target_price": target_price,
        "reasons": reasons,
    }


# ---------------------------------------------------------
# 6. SIDEBAR: WHOLE-MARKET DISCOVERY & FILTERS
# ---------------------------------------------------------
st.title("📈 AI Whole-Market Scanner, Price Screener & Analyst Terminal")

with st.sidebar:
    st.header("1. Market Discovery Mode")
    scan_mode = st.radio(
        "Where should the app find stocks?",
        options=[
            "🌐 Live Market Movers (Whole Market Auto-Scan)",
            "🏛️ S&P 500 Universe (Batch Scan)",
            "✏️ Custom Watchlist",
        ],
    )

    if scan_mode == "🌐 Live Market Movers (Whole Market Auto-Scan)":
        scan_count = st.slider("Number of Top Market Movers to Analyze", min_value=10, max_value=35, value=20, step=5)
        tickers = get_live_market_movers(max_tickers=scan_count)
        st.caption(f"Auto-discovered **{len(tickers)}** most active & top-gaining US stocks.")
    elif scan_mode == "🏛️ S&P 500 Universe (Batch Scan)":
        sp500 = get_sp500_tickers()
        batch_start = st.number_input("S&P 500 Starting Index (0–475)", min_value=0, max_value=max(0, len(sp500) - 25), value=0, step=25)
        tickers = sp500[batch_start : batch_start + 25]
        st.caption(f"Scanning S&P 500 stocks #{batch_start+1} to #{batch_start+len(tickers)} of {len(sp500)}.")
    else:
        default_tickers = "NVDA, AAPL, MSFT, TSLA, AMD, AMZN, META, PLTR, SOFI, F, INTC, NFLX"
        watchlist_input = st.text_area("Enter Tickers (comma-separated)", value=default_tickers, height=90)
        tickers = list(dict.fromkeys([t.strip().upper() for t in watchlist_input.split(",") if t.strip()]))

    gemini_key = st.text_input(
        "Gemini API Key (optional)",
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Enables catalyst classification, duplicate filtering, and Ask-the-Analyst chat.",
    )

    st.divider()
    st.header("2. Price-Range Screener Filters")
    min_price = st.number_input("Min Stock Price ($)", min_value=0.0, value=0.0, step=5.0)
    max_price = st.number_input("Max Stock Price ($)", min_value=1.0, value=2000.0, step=25.0)
    direction_filter = st.selectbox(
        "Direction Filter",
        options=["All Stocks", "Bullish Only (Headed Up)", "Strong Buy Setups Only", "Bearish Only"],
    )
    min_rvol = st.slider("Min Relative Volume (RVOL)", min_value=0.0, max_value=3.0, value=0.0, step=0.1)

    if st.button("🔄 Refresh Live Market Feed", use_container_width=True):
        st.cache_data.clear()


# ---------------------------------------------------------
# 7. TABS: WHOLE-MARKET SCANNER vs. DEEP-DIVE ANALYST
# ---------------------------------------------------------
tab_scanner, tab_deepdive = st.tabs(["🚀 Whole-Market Opportunity Scanner", "🔍 Deep-Dive & Ask AI Analyst"])

with tab_scanner:
    st.subheader("Market-Wide Opportunity Radar & Volatility Price-Range Recommendations")
    st.caption(
        f"Source: **{scan_mode}** | Price Range: **${min_price:,.2f} – ${max_price:,.2f}** | "
        f"Filter: **{direction_filter}**"
    )

    scan_rows = []
    progress_bar = st.progress(0, text="Scanning market feed...")

    for idx, t in enumerate(tickers):
        progress_bar.progress((idx + 1) / max(len(tickers), 1), text=f"Analyzing {t} ({idx+1}/{len(tickers)})...")
        df_t = fetch_stock_data(t, period="6mo")
        if df_t.empty or len(df_t) < 25:
            continue

        news_t = fetch_ticker_news(t, max_items=5)
        rated_t = rate_news_with_gemini(t, news_t, gemini_key)
        sig = compute_composite_outlook(df_t, rated_t)

        if not (min_price <= sig["price"] <= max_price):
            continue
        if sig["rvol"] < min_rvol:
            continue
        if direction_filter == "Bullish Only (Headed Up)" and sig["direction"] != "Bullish":
            continue
        if direction_filter == "Strong Buy Setups Only" and sig["recommendation"] != "STRONG BUY SETUP":
            continue
        if direction_filter == "Bearish Only" and sig["direction"] != "Bearish":
            continue

        top_headline = rated_t[0]["title"] if rated_t else "No recent headlines"
        scan_rows.append({
            "Ticker": t,
            "Price ($)": sig["price"],
            "Daily %": sig["pct_change"],
            "Signal Score": sig["composite_score"],
            "Recommendation": sig["recommendation"],
            "Suggested Entry Zone": sig["entry_zone"],
            "Target Price (2.5x ATR)": sig["target_price"],
            "Stop-Loss (1.5x ATR)": sig["stop_loss"],
            "RVOL": f"{sig['rvol']}x",
            "20D Volatility": f"{sig['volatility_20d']}%",
            "News Score": sig["avg_news_score"],
            "Top Catalyst": top_headline[:75] + ("..." if len(top_headline) > 75 else ""),
        })

    progress_bar.empty()

    if not scan_rows:
        st.warning("No stocks from this scan matched your price range or filter settings. Try widening your price range in the sidebar.")
    else:
        results_df = pd.DataFrame(scan_rows).sort_values(by="Signal Score", ascending=False)
        top_picks = results_df[results_df["Signal Score"] >= 1.2]
        if not top_picks.empty:
            st.success(f"Found **{len(top_picks)}** stock(s) in your price range currently trending in a favorable direction.")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Price ($)": st.column_config.NumberColumn(format="$%.2f"),
                "Daily %": st.column_config.NumberColumn(format="%+.2f%%"),
                "Signal Score": st.column_config.NumberColumn(format="%+.2f"),
                "News Score": st.column_config.NumberColumn(format="%+.2f"),
            },
        )

with tab_deepdive:
    selected_ticker = st.selectbox("Choose a Discovered Stock to Inspect", options=tickers or ["NVDA"])
    df = fetch_stock_data(selected_ticker, period="6mo")

    if df.empty or len(df) < 25:
        st.error(f"Could not retrieve enough data for {selected_ticker}.")
        st.stop()

    articles = fetch_ticker_news(selected_ticker, max_items=8)
    rated_news = rate_news_with_gemini(selected_ticker, articles, gemini_key)
    signal = compute_composite_outlook(df, rated_news)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"{selected_ticker} Price", f"${signal['price']:,.2f}", f"{signal['pct_change']:+.2f}%")
    c2.metric("Recommendation", signal["recommendation"], f"Score: {signal['composite_score']:+.2f}")
    c3.metric("Suggested Entry", signal["entry_zone"], f"Target: {signal['target_price']}", delta_color="off")
    c4.metric("Volatility Stop-Loss", signal["stop_loss"], f"20D Vol: {signal['volatility_20d']}%", delta_color="off")
    c5.metric("Volume & News", f"{signal['rvol']}x Vol", f"News: {signal['avg_news_score']:+.2f}", delta_color="off")

    with st.expander("Signal Reasoning & Volatility Levels", expanded=True):
        for r in signal["reasons"]:
            st.write(f"- {r}")

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.72, 0.28])
    fig.add_trace(
        go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"),
        row=1, col=1,
    )
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], line=dict(color="#2962FF", width=1.5), name="SMA 20"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], line=dict(color="#FF6D00", width=1.5), name="SMA 50"), row=1, col=1)
    vol_colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, name="Volume"), row=2, col=1)
    fig.update_layout(height=460, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"📰 Catalyst-Tagged News for {selected_ticker}")
    if not rated_news:
        st.info("No recent news articles found.")
    else:
        for item in rated_news:
            badge = "🟢" if item["sentiment_score"] > 0.15 else ("🔴" if item["sentiment_score"] < -0.15 else "🟡")
            dup_tag = " • *(Duplicate story — reduced weight)*" if item.get("is_duplicate_story") else ""
            with st.container(border=True):
                left, right = st.columns([4, 1])
                with left:
                    title_md = f"**[{item['title']}]({item['link']})**" if item["link"] else f"**{item['title']}**"
                    st.markdown(f"{badge} {title_md}")
                    st.caption(f"Catalyst: **{item['catalyst_type']}** | {item['publisher']} • {item['published']}{dup_tag}")
                with right:
                    st.markdown(f"**{item['sentiment_label']}** (`{item['sentiment_score']:+.2f}`)")
                    st.markdown(f"Impact: **{item['expected_impact']}**")
                st.write(item["reasoning"])

    st.divider()
    st.subheader(f"💬 Ask the AI Analyst About {selected_ticker}")
    user_q = st.chat_input(f"Ask a question about {selected_ticker}'s trend, volatility, or news catalysts...")
    if user_q:
        with st.chat_message("user"):
            st.write(user_q)
        with st.chat_message("assistant"):
            if not gemini_key:
                st.info("Paste a free Gemini API key in the sidebar to chat with the AI analyst about live stock data.")
            else:
                try:
                    client = genai.Client(api_key=gemini_key)
                    news_summary = "\n".join(
                        [f"- [{n['catalyst_type']}] {n['title']} (Score: {n['sentiment_score']:+.2f}): {n['reasoning']}" for n in rated_news]
                    )
                    context_prompt = (
                        f"You are an objective equity research assistant. Answer the user's question about {selected_ticker} "
                        f"using ONLY the live market metrics and news catalysts below. Keep it clear, concise, and grounded.\n\n"
                        f"Live Metrics for {selected_ticker}:\n"
                        f"- Current Price: ${signal['price']} ({signal['pct_change']:+.2f}%)\n"
                        f"- Composite Score: {signal['composite_score']:+.2f} ({signal['recommendation']})\n"
                        f"- 20D Annualized Volatility: {signal['volatility_20d']}% ({signal['vol_regime']})\n"
                        f"- Relative Volume (RVOL): {signal['rvol']}x\n"
                        f"- RSI (14): {signal['rsi']}\n"
                        f"- Volatility Entry Zone: {signal['entry_zone']} | Target: {signal['target_price']} | Stop: {signal['stop_loss']}\n\n"
                        f"Recent News Catalysts:\n{news_summary}\n\n"
                        f"User Question: {user_q}"
                    )
                    reply = client.models.generate_content(model="gemini-3.8-flash", contents=context_prompt)
                    st.write(reply.text)
                except Exception as err:
                    st.error(f"Could not reach Gemini API: {err}")
