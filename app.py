import time
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np
import streamlit as st
from streamlit_autorefresh import st_autorefresh

API = "https://apiv2.nobitex.ir"
st.set_page_config(page_title="Nobitex Spot Signal Scanner", page_icon="📈", layout="wide")
st.title("📈 اسکنر سیگنال اسپات نوبیتکس")
st.caption("فقط تحلیل و هشدار؛ بدون اتصال به حساب، کیف پول یا ثبت سفارش. داده‌ها از API عمومی نوبیتکس دریافت می‌شوند.")

with st.sidebar:
    st.header("تنظیمات")
    quote = st.selectbox("بازار مبنا", ["USDT", "IRT"], index=0)
    fee_pct = st.number_input("کارمزد هر سمت معامله (%)", min_value=0.0, max_value=2.0, value=0.25, step=0.05)
    max_coins = st.slider("تعداد ارزهای بررسی‌شونده", 5, 50, 20)
    refresh = st.selectbox("بازه به‌روزرسانی", [5, 15, 30, 60], index=1, format_func=lambda x: f"هر {x} دقیقه")
    min_net = st.number_input("حداقل سود خالص هدف اول (%)", 0.0, 20.0, 1.0, 0.25)
    st.caption("کارمزد پیش‌فرض ۰٫۲۵٪ صرفاً تخمینی است؛ نرخ واقعی حساب خود را وارد کنید.")

st_autorefresh(interval=refresh * 60 * 1000, key="nobitex_refresh")

@st.cache_data(ttl=60)
def get_stats(quote):
    r = requests.get(f"{API}/market/stats", params={"dstCurrency": quote.lower()}, timeout=15)
    r.raise_for_status()
    data = r.json()
    if data.get("status") != "ok":
        raise RuntimeError(data)
    return data.get("stats", {})

def get_candles(symbol):
    end = int(time.time())
    start = end - 240 * 3600
    params = {"symbol": symbol, "resolution": "60", "from": start, "to": end}
    r = requests.get(f"{API}/market/udf/history", params=params, timeout=15)
    r.raise_for_status()
    j = r.json()
    if j.get("s") != "ok" or not j.get("c"):
        return None
    df = pd.DataFrame({"time": pd.to_datetime(j["t"], unit="s"), "open": j["o"],
                       "high": j["h"], "low": j["l"], "close": j["c"], "volume": j.get("v", [])})
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().sort_values("time").drop_duplicates("time")

def indicators(df):
    d = df.copy()
    d["ema20"] = d.close.ewm(span=20, adjust=False).mean()
    d["ema50"] = d.close.ewm(span=50, adjust=False).mean()
    delta = d.close.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    d["rsi"] = 100 - 100 / (1 + rs)
    ema12 = d.close.ewm(span=12, adjust=False).mean()
    ema26 = d.close.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    prev = d.close.shift(1)
    tr = pd.concat([(d.high-d.low), (d.high-prev).abs(), (d.low-prev).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["vol_avg"] = d.volume.rolling(20).mean()
    return d.dropna()

def scan_one(symbol, stats, fee_pct):
    df = get_candles(symbol)
    if df is None or len(df) < 70:
        return None
    d = indicators(df)
    if len(d) < 3:
        return None
    x, p = d.iloc[-1], d.iloc[-2]
    entry = float(x.close)
    atr = float(x.atr)
    if not np.isfinite(atr) or atr <= 0:
        return None
    stop = entry - 1.5 * atr
    tp1 = entry + 1.5 * atr
    tp2 = entry + 2.5 * atr
    fee_round = 2 * fee_pct / 100
    net1 = ((tp1 / entry) - 1 - fee_round) * 100
    net2 = ((tp2 / entry) - 1 - fee_round) * 100
    vol_ok = x.volume >= x.vol_avg if pd.notna(x.vol_avg) else False
    trend = x.close > x.ema20 > x.ema50
    momentum = 50 < x.rsi < 70 and x.macd > x.macd_signal
    fresh_cross = p.close <= p.ema20 and x.close > x.ema20
    score = sum([trend, momentum, vol_ok, fresh_cross])
    if trend and momentum and net1 >= min_net:
        signal = "خرید" if score >= 3 else "زیرنظر"
    elif x.close < x.ema20 or x.rsi >= 75:
        signal = "خروج/احتیاط"
    else:
        signal = "صبر"
    return {
        "ارز": symbol.replace(quote, "") if False else symbol,
        "سیگنال": signal,
        "امتیاز": f"{score}/4",
        "قیمت ورود": entry,
        "حد ضرر": stop,
        "هدف ۱": tp1,
        "هدف ۲": tp2,
        "سود خالص هدف ۱٪": net1,
        "سود خالص هدف ۲٪": net2,
        "RSI": float(x.rsi),
        "زمان کندل": x.time.strftime("%Y-%m-%d %H:%M"),
    }

try:
    stats = get_stats(quote)
    pairs = []
    for key, val in stats.items():
        if "-" not in key or val.get("isClosed", False):
            continue
        base, dst = key.split("-", 1)
        if dst.lower() == quote.lower():
            pairs.append((base.upper() + quote, float(val.get("volumeDst") or 0)))
    pairs = sorted(pairs, key=lambda z: z[1], reverse=True)[:max_coins]
    if not pairs:
        st.warning(f"در حال حاضر بازار فعالی با مظنه {quote} از API دریافت نشد.")
    else:
        rows, errors = [], []
        progress = st.progress(0)
        status = st.empty()
        for i, (symbol, _) in enumerate(pairs, 1):
            status.write(f"در حال بررسی {symbol} ({i}/{len(pairs)})")
            try:
                result = scan_one(symbol, stats, fee_pct)
                if result:
                    rows.append(result)
            except Exception as e:
                errors.append(f"{symbol}: {e}")
            progress.progress(i / len(pairs))
        status.empty()
        progress.empty()
        if rows:
            dfout = pd.DataFrame(rows)
            priority = {"خرید": 0, "زیرنظر": 1, "صبر": 2, "خروج/احتیاط": 3}
            dfout["_order"] = dfout["سیگنال"].map(priority)
            dfout = dfout.sort_values(["_order", "امتیاز"], ascending=[True, False]).drop(columns="_order")
            buys = dfout[dfout["سیگنال"] == "خرید"]
            c1, c2, c3 = st.columns(3)
            c1.metric("ارزهای بررسی‌شده", len(pairs))
            c2.metric("سیگنال خرید", len(buys))
            c3.metric("آخرین به‌روزرسانی", datetime.now().strftime("%H:%M:%S"))
            st.subheader("سیگنال‌ها و فرصت‌های زیرنظر")
            st.dataframe(dfout, use_container_width=True, hide_index=True,
                         column_config={
                             "قیمت ورود": st.column_config.NumberColumn(format="%.8g"),
                             "حد ضرر": st.column_config.NumberColumn(format="%.8g"),
                             "هدف ۱": st.column_config.NumberColumn(format="%.8g"),
                             "هدف ۲": st.column_config.NumberColumn(format="%.8g"),
                             "سود خالص هدف ۱٪": st.column_config.NumberColumn(format="%.2f%%"),
                             "سود خالص هدف ۲٪": st.column_config.NumberColumn(format="%.2f%%"),
                             "RSI": st.column_config.NumberColumn(format="%.1f"),
                         })
            st.download_button("دانلود نتایج CSV", dfout.to_csv(index=False).encode("utf-8-sig"),
                               "nobitex_signals.csv", "text/csv")
        else:
            st.info("داده کافی برای تولید سیگنال دریافت نشد. چند دقیقه دیگر دوباره اجرا کن.")
        if errors:
            with st.expander("خطاهای دریافت داده"):
                st.write("\n".join(errors[:10]))
except Exception as e:
    st.error(f"خطا در دریافت اطلاعات از API نوبیتکس: {e}")
    st.info("اتصال اینترنت، دسترسی به apiv2.nobitex.ir و وضعیت API را بررسی کن.")

st.divider()
st.subheader("روش استفاده")
st.markdown("""
1. برنامه را اجرا کن و بازار USDT یا IRT را انتخاب کن.
2. کارمزد واقعی حساب خودت را وارد کن؛ مقدار پیش‌فرض صرفاً تخمینی است.
3. «خرید» یعنی شروط روند و مومنتوم در کندل یک‌ساعته برقرارند؛ «زیرنظر» یعنی بخشی از شروط برقرار است.
4. قیمت ورود، حد ضرر و هدف‌ها بر اساس آخرین کندل کامل/دریافتی و ATR تخمین زده می‌شوند؛ قیمت اجرا را قبل از سفارش با دفتر سفارش‌ها تطبیق بده.
""")
st.warning("این ابزار توصیه مالی یا تضمین سود نیست. سیگنال‌ها ممکن است خطا کنند؛ از سرمایه‌ای که توان از دست دادنش را نداری استفاده نکن. سود خالص فقط کارمزد رفت‌وبرگشت معامله را کم می‌کند و لغزش قیمت، اختلاف اسپرد، مالیات و هزینه انتقال را تضمیناً پوشش نمی‌دهد. هیچ API Key یا رمز عبوری وارد نکن.")
