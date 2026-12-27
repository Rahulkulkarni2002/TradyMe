"""OUTSIDE INFORMATION for gold and forex: free daily US numbers from FRED (the St. Louis Fed's data site, no key needed).

    python -m research.macro        download / refresh   → data/history/news/macro_daily.parquet

  DGS10    US 10-year interest rate            DGS2     US 2-year interest rate
  DFII10   US 10-year REAL interest rate (after inflation): the number gold follows most closely
  T10Y2Y   10-year minus 2-year rate           VIXCLS   the stock market's fear index
  USEPUINDXD  news-based US economic policy uncertainty (Baker, Bloom, Davis)   WLEMUINDXD  news-based stock market uncertainty

These are daily closing values. A candle on day T only ever sees values up to day T − 1 (yesterday's close), so
nothing from the future is used. (Live, FRED publishes a day late; the app would need a faster source for these.)
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from . import store

SERIES = ["DGS10", "DGS2", "DFII10", "T10Y2Y", "VIXCLS"]
EXPECT = ["T5YIE", "T10YIE", "DTWEXBGS", "DCOILWTICO"]      # day 9: expected inflation (5 and 10 years), the broad US dollar, oil
NEWS = ["USEPUINDXD", "WLEMUINDXD"]                      # day 8: daily NEWS-based uncertainty indexes (counts of newspaper stories)
FED = ["DFEDTARU"]                                      # day 12: the Fed's interest rate (top of its target range), to see what each rate decision did
PATH = store.NEWS / "macro_daily.parquet"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}&cosd=2013-01-01"


def download() -> pd.DataFrame:
    import requests
    cols = {}
    for sid in SERIES + NEWS + EXPECT + FED:
        r = requests.get(URL.format(id=sid), timeout=60)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        cols[sid] = pd.to_numeric(d.iloc[:, 1], errors="coerce").set_axis(pd.to_datetime(d.iloc[:, 0]))
        print(f"   {sid}: {cols[sid].notna().sum():,} days, up to {cols[sid].dropna().index.max().date()}", flush=True)
    D = pd.DataFrame(cols).sort_index().dropna(how="all")
    PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(PATH)
    return D


def inputs(index: pd.DatetimeIndex, series: list[str] | None = None, path=None) -> pd.DataFrame:
    """Inputs for candles at `index`: for each number, where it stands against the last 60 days, and its change over
    1, 5 and 20 days (in units of a normal day's change). Empty table when the file is not on this computer."""
    path = path or PATH
    if not path.exists():
        return pd.DataFrame(index=index)
    D = pd.read_parquet(path)
    D = D[[c for c in (series or SERIES) if c in D.columns]].ffill(limit=5)
    if D.empty:
        return pd.DataFrame(index=index)
    out = {}
    for sid in D.columns:
        s = D[sid]
        day = s.diff().rolling(60, min_periods=20).std().replace(0, np.nan)
        out[f"mac_{sid}_level"] = ((s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)).clip(-5, 5)
        for n in (1, 5, 20):
            out[f"mac_{sid}_chg{n}"] = ((s - s.shift(n)) / (day * np.sqrt(n))).clip(-6, 6)
    F = pd.DataFrame(out)
    F.index = (F.index + pd.Timedelta(days=1)).tz_localize("UTC")          # day D's close is usable from day D + 1
    F = F[~F.index.duplicated()].sort_index()
    idx = index if index.tz is not None else index.tz_localize("UTC")
    return F.reindex(idx.normalize().unique(), method="ffill", limit=6).reindex(idx.normalize()).set_axis(index).astype("float32")


# Day 9 · NEWS TONE from GDELT (gdeltproject.org, free, no key): every day, the average tone (positive or negative
# wording) of the world's online news stories that mention a topic. Goes back to 2017.
TONE = {"gold": '"gold price"', "fed": '"federal reserve"', "inflation": "inflation", "bitcoin": "bitcoin", "war": "(war OR sanctions)"}
TONE_PATH = store.NEWS / "news_tone.parquet"
TONE_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def download_tone() -> pd.DataFrame:
    """One request per topic, slowly (the service allows one every 5 seconds). Keeps what it already has if a topic fails.
    Two numbers per topic: tone_ (how positive or negative the stories are) and vol_ (what share of ALL news is about it)."""
    import time

    import requests
    old = pd.read_parquet(TONE_PATH) if TONE_PATH.exists() else pd.DataFrame()
    cols = {c: old[c] for c in old.columns}
    fresh = pd.Timestamp.now().normalize() - pd.Timedelta(days=2)
    for mode, pre in (("timelinetone", "tone"), ("timelinevol", "vol")):
        for name, q in TONE.items():
            col = f"{pre}_{name}"
            if col in cols and cols[col].dropna().index.max() >= fresh:
                continue                                         # already up to date
            for attempt in range(3):
                time.sleep(8 + 20 * attempt)
                try:
                    r = requests.get(TONE_URL, params={"query": q, "mode": mode, "format": "json", "startdatetime": "20170101000000",
                                                       "enddatetime": pd.Timestamp.now(tz="UTC").strftime("%Y%m%d%H%M%S")}, timeout=120)
                    rows = r.json()["timeline"][0]["data"]
                    s = pd.Series({pd.to_datetime(x["date"][:8]): float(x["value"]) for x in rows}).groupby(level=0).mean().sort_index()
                    if len(s) > 200:
                        cols[col] = s
                        print(f"   news · {col}: {len(s):,} days, up to {s.index.max().date()}", flush=True)
                        break
                except Exception as e:                           # refused, too many requests, or an unexpected answer
                    print(f"   news · {col}: try {attempt + 1} failed ({str(e)[:80]})", flush=True)
    D = pd.DataFrame(cols).sort_index()
    if len(D):
        TONE_PATH.parent.mkdir(parents=True, exist_ok=True)
        D.to_parquet(TONE_PATH)
    return D


def tone_inputs(index: pd.DatetimeIndex, prefix: str = "tone_") -> pd.DataFrame:
    if not TONE_PATH.exists():
        return pd.DataFrame(index=index)
    return inputs(index, [c for c in pd.read_parquet(TONE_PATH).columns if c.startswith(prefix)], TONE_PATH)


# Day 11 · PUBLIC ATTENTION from Wikipedia (wikimedia.org, free, no key): how many people read an article each day,
# back to July 2015 (Moat et al. 2013, "Quantifying Wikipedia usage patterns before stock market moves").
WIKI = {"gold": "Gold", "gold_asset": "Gold_as_an_investment", "bitcoin": "Bitcoin", "inflation": "Inflation", "fed": "Federal_Reserve",
        "recession": "Recession", "rates": "Interest_rate", "crash": "Stock_market_crash"}
WIKI_PATH = store.NEWS / "wiki_views.parquet"
WIKI_URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{a}/daily/20150701/{end}"


# Day 22 · WORLD TROUBLE: the same count for pages about war, sanctions, tariffs, bank runs and debt (gold is bought in a crisis).
WIKI_WORLD = {"war": "War", "sanctions": "International_sanctions", "tariff": "Tariff", "bankrun": "Bank_run", "crisis": "Financial_crisis",
              "debt": "National_debt_of_the_United_States", "nuclear": "Nuclear_warfare", "safehaven": "Safe_haven"}
WIKI_WORLD_PATH = store.NEWS / "wiki_world.parquet"


def download_wiki(WIKI: dict = WIKI, WIKI_PATH=WIKI_PATH) -> pd.DataFrame:
    import time

    import requests
    old = pd.read_parquet(WIKI_PATH) if WIKI_PATH.exists() else pd.DataFrame()
    cols = {c: old[c] for c in old.columns}
    fresh = pd.Timestamp.now().normalize() - pd.Timedelta(days=3)
    for name, art in WIKI.items():
        col = f"wiki_{name}"
        if col in cols and cols[col].dropna().index.max() >= fresh:
            continue                                             # already up to date
        for attempt in range(4):
            try:
                time.sleep(2 + 15 * attempt)
                r = requests.get(WIKI_URL.format(a=art, end=pd.Timestamp.now(tz="UTC").strftime("%Y%m%d")), headers={"User-Agent": "research-script/1.0"}, timeout=60)
                r.raise_for_status()
                v = pd.Series({pd.to_datetime(x["timestamp"][:8]): float(x["views"]) for x in r.json()["items"]}).sort_index()
                if len(v) > 200:
                    cols[col] = np.log1p(v)                      # log: a day with 10× the readers is one step, not ten
                    print(f"   wikipedia · {name}: {len(v):,} days, up to {v.index.max().date()}", flush=True)
                    break
            except Exception as e:
                print(f"   wikipedia · {name}: try {attempt + 1} failed ({str(e)[:60]})", flush=True)
    D = pd.DataFrame(cols).sort_index()
    if len(D):
        WIKI_PATH.parent.mkdir(parents=True, exist_ok=True)
        D.to_parquet(WIKI_PATH)
    return D


def wiki_inputs(index: pd.DatetimeIndex, WIKI_PATH=WIKI_PATH) -> pd.DataFrame:
    if not WIKI_PATH.exists():
        return pd.DataFrame(index=index)
    # one extra day of delay: the count for day D is published during day D + 1, so it is used from day D + 2
    F = inputs(index - pd.Timedelta(days=1), list(pd.read_parquet(WIKI_PATH).columns), WIKI_PATH)
    return F.set_axis(index)


# Day 13 · FED WORDS: the text of every scheduled rate-decision statement (federalreserve.gov, free, no key). For each
# meeting: how "tight" or "easy" the wording is (a small word list), how much the text changed from the meeting before,
# and whether anyone voted against. Wording changes are known to move markets (Ehrmann and Talmi 2020).
WORDS_PATH = store.NEWS / "fed_words.parquet"
WORDS_URL = "https://www.federalreserve.gov/newsevents/pressreleases/monetary{d}a.htm"
TIGHT = {"elevated", "tighten", "tightening", "firming", "increase", "increases", "raise", "raising", "strong", "strengthened", "solid", "robust",
         "upside", "restrictive", "pressures", "higher", "picked", "accelerated", "expand", "expanding"}
EASY = {"accommodative", "accommodation", "lower", "lowering", "cut", "reduce", "reducing", "weak", "weakened", "slowed", "slow", "slowing", "downside",
        "decline", "declined", "declines", "soft", "softened", "easing", "eased", "patient", "subdued", "muted", "below", "support", "moderated"}


def _statement(page: str) -> tuple[str, bool]:
    import html
    import re
    t = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
    t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))
    ends = [i for i in (t.find(x) for x in ("Voting for", "For media inquiries", "Implementation Note issued")) if i > 0]
    if not ends:
        return "", False
    b = min(ends)
    vote = re.search(r"by an? \d+\s*[–-]\s*(\d+) vote", t)       # since June 2026 the statement gives the vote as "12 – 0"
    return t[t[:b].rfind("-->") + 3:b].strip(), ("Voting against" in t[b:]) or bool(vote and int(vote.group(1)) > 0)


def download_fed_words(days: list[str]) -> pd.DataFrame:
    """One row per meeting day in `days` (YYYY-MM-DD). Keeps what is already saved and only fetches the missing days."""
    import difflib
    import re
    import time
    import requests
    old = pd.read_parquet(WORDS_PATH) if WORDS_PATH.exists() else pd.DataFrame()
    texts = dict(zip(old.index.strftime("%Y-%m-%d"), old["text"])) if len(old) else {}
    against = dict(zip(old.index.strftime("%Y-%m-%d"), old["against"])) if len(old) else {}
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    for d in days:
        if d in texts or pd.Timestamp(d) + pd.Timedelta(hours=14, minutes=10) > today:
            continue
        try:
            r = requests.get(WORDS_URL.format(d=d.replace("-", "")), timeout=60, headers={"User-Agent": "research-script/1.0"})
            if r.status_code == 200:
                txt, no = _statement(r.content.decode("utf-8", errors="ignore"))
                if len(txt) > 300:
                    texts[d], against[d] = txt, float(no)
        except Exception:
            pass
        time.sleep(0.5)
    if not texts:
        return pd.DataFrame()
    rows, prev = [], None
    for d in sorted(texts):
        w = re.findall(r"[a-z]+", texts[d].lower())
        tone = (sum(x in TIGHT for x in w) - sum(x in EASY for x in w)) / max(len(w), 1) * 100
        change = 1 - difflib.SequenceMatcher(None, prev, w, autojunk=False).ratio() if prev is not None else np.nan
        rows.append({"day": pd.Timestamp(d), "tone": tone, "change": change, "words": len(w), "against": against[d], "text": texts[d]})
        prev = w
    D = pd.DataFrame(rows).set_index("day")
    WORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(WORDS_PATH)
    return D


# Day 14 · GOLD'S COUSINS: daily prices of markets that move with gold (Yahoo Finance chart data, free, no key): silver,
# gold-mining shares, copper, the gold fund GLD (price and how much of it traded) and the gold fear index. Used from the next day.
COUSINS = {"silver": "SI=F", "miners": "GDX", "copper": "HG=F", "goldfund": "GLD", "goldfear": "^GVZ"}
COUSINS_PATH = store.NEWS / "gold_cousins.parquet"
COUSINS_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{t}?period1={start}&period2={end}&interval=1d"


def download_cousins(tickers: dict | None = None, path=None) -> pd.DataFrame:
    """Fetched in 2-year pieces (one long request can come back shortened) and merged with what is already saved."""
    import time
    from urllib.parse import quote
    import requests
    tickers, path = tickers or COUSINS, path or COUSINS_PATH
    cols, now = {}, int(time.time())
    starts = list(range(1356998400, now, 2 * 365 * 86400))
    for name, tick in tickers.items():
        close, vol = [], []
        for a in starts:
            for wait in (0, 5, 20, 60):
                time.sleep(wait + 0.3)
                try:
                    r = requests.get(COUSINS_URL.format(t=quote(tick), start=a, end=min(a + 2 * 365 * 86400, now)), timeout=60, headers={"User-Agent": "research-script/1.0"})
                    if r.status_code != 200:
                        continue
                    res = r.json()["chart"]["result"][0]
                    day = pd.to_datetime(res.get("timestamp") or [], unit="s").normalize()
                    q = res["indicators"]["quote"][0]
                    close.append(pd.Series(q.get("close") or [], index=day, dtype="float64"))
                    vol.append(pd.Series(q.get("volume") or [], index=day, dtype="float64"))
                    break
                except Exception:
                    continue
        if close:
            c = pd.concat(close)
            cols[name] = c[~c.index.duplicated(keep="last")].sort_index()
            if name == "goldfund":
                v = pd.concat(vol)
                cols["goldfund_traded"] = np.log1p(v[~v.index.duplicated(keep="last")].sort_index())
            print(f"   {name}: {cols[name].notna().sum():,} days, {cols[name].dropna().index.min().date()} to {cols[name].dropna().index.max().date()}", flush=True)
    if not cols:
        return pd.DataFrame()
    D = pd.DataFrame(cols).sort_index().dropna(how="all")
    if path.exists():                                       # keep older days that are already saved
        D = D.combine_first(pd.read_parquet(path))
    if "fedfutures" in D.columns:                            # the price is 100 minus the interest rate the market expects
        D["expected_rate"] = 100 - D["fedfutures"]
        if "bill3m" in D.columns:
            D["expected_gap"] = D["bill3m"] - D["expected_rate"]     # 3 months ahead against this month: above 0 = rises expected
    path.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(path)
    return D


# Day 15 · WHAT THE MARKET EXPECTS FROM THE FED (Yahoo Finance chart data, free, no key): the Fed funds future (its price
# is 100 minus the rate traders expect this month) and the 3-month US bill rate. Used from the next day.
EXPECTED = {"fedfutures": "ZQ=F", "bill3m": "^IRX"}
EXPECTED_PATH = store.NEWS / "fed_expected.parquet"


# Day 17 · FED MINUTES: the days the Fed published the detailed notes of each rate meeting (2 pm New York, about three
# weeks after the meeting; the dates are on the Fed's own calendar pages, free, no key). A scheduled news event.
MINUTES_PATH = store.NEWS / "fed_minutes.parquet"
MINUTES_URLS = ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"] + [
    f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" for y in range(2015, 2021)]


def download_fed_minutes() -> pd.DataFrame:
    import html
    import re
    import time
    import requests
    days = set(pd.read_parquet(MINUTES_PATH)["day"]) if MINUTES_PATH.exists() else set()
    for url in MINUTES_URLS:
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "research-script/1.0"})
            if r.status_code == 200:
                t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", r.content.decode("utf-8", errors="ignore"))))
                for d in re.findall(r"[Rr]eleased\s+([A-Z][a-z]+ \d{1,2}, \d{4})", t):
                    days.add(pd.Timestamp(d))
        except Exception:
            pass
        time.sleep(0.5)
    if not days:
        return pd.DataFrame()
    D = pd.DataFrame({"day": sorted(days)})
    MINUTES_PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(MINUTES_PATH)
    return D


# Day 19 · FED SPEECHES: when each Fed governor spoke in public (date and time, from the Fed's own list; free, no key).
SPEECH_PATH = store.NEWS / "fed_speeches.parquet"


def download_fed_speeches() -> pd.DataFrame:
    import json
    import re
    import time
    import requests
    H = {"User-Agent": "research-script/1.0"}
    rows = []
    try:                                                     # the full list with times (New York time)
        r = requests.get("https://www.federalreserve.gov/json/ne-speeches.json", timeout=60, headers=H)
        for x in json.loads(r.content.decode("utf-8-sig")):
            if isinstance(x, dict) and x.get("d") and x.get("l"):
                who = str(x.get("s", ""))
                rows.append({"when": pd.Timestamp(x["d"]), "link": x["l"], "chair": float(bool(re.search(r"(?<!Vice )Chair(man)? ", who)) and "Vice Chair" not in who)})
    except Exception:
        pass
    have = {x["link"] for x in rows}
    first = min([x["when"].year for x in rows], default=2027)
    for y in range(2015, first + 1):                         # older years: the yearly pages give the day only (noon is assumed)
        try:
            r = requests.get(f"https://www.federalreserve.gov/newsevents/speech/{y}-speeches.htm", timeout=60, headers=H)
            for name, d, k in re.findall(r"/newsevents/speech/([a-z]+)(\d{8})([a-z])\.htm", r.content.decode("utf-8", errors="ignore")):
                link = f"/newsevents/speech/{name}{d}{k}.htm"
                if link not in have:
                    have.add(link)
                    rows.append({"when": pd.Timestamp(d) + pd.Timedelta(hours=12), "link": link, "chair": float(name == "yellen")})
        except Exception:
            pass
        time.sleep(0.5)
    if not rows:
        return pd.DataFrame()
    D = pd.DataFrame(rows).drop_duplicates("link").sort_values("when").reset_index(drop=True)
    if SPEECH_PATH.exists():
        D = pd.concat([pd.read_parquet(SPEECH_PATH), D]).drop_duplicates("link", keep="last").sort_values("when").reset_index(drop=True)
    SPEECH_PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(SPEECH_PATH)
    return D


# Day 20 · FED TESTIMONY: when a Fed governor answered questions in Congress (date and time, from the Fed's own list; free, no key).
TESTIMONY_PATH = store.NEWS / "fed_testimony.parquet"


def download_fed_testimony() -> pd.DataFrame:
    import json
    import re
    import requests
    try:
        r = requests.get("https://www.federalreserve.gov/json/ne-testimony.json", timeout=60, headers={"User-Agent": "research-script/1.0"})
        rows = [{"when": pd.Timestamp(x["d"]), "link": x["l"], "chair": float(bool(re.match(r"Chair(man)? ", str(x.get("s", ""))))),
                 "report": float("Monetary Policy Report" in str(x.get("t", "")))}
                for x in json.loads(r.content.decode("utf-8-sig")) if isinstance(x, dict) and x.get("d") and x.get("l")]
    except Exception:
        rows = []
    if not rows:
        return pd.DataFrame()
    D = pd.DataFrame(rows)
    if TESTIMONY_PATH.exists():
        D = pd.concat([pd.read_parquet(TESTIMONY_PATH), D])
    D = D.drop_duplicates("link", keep="last").sort_values("when").reset_index(drop=True)
    TESTIMONY_PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(TESTIMONY_PATH)
    return D


# Day 21 · FED PRESS RELEASES: every announcement of the Fed with date and time (the Fed's own list; free, no key).
PRESS_PATH = store.NEWS / "fed_press.parquet"
ROUTINE = ("issues FOMC statement", "Minutes of the", "economic projections", "tentative schedule", "tentative meeting schedule", "meeting schedule")


def download_fed_press() -> pd.DataFrame:
    import html
    import json
    import requests
    try:
        r = requests.get("https://www.federalreserve.gov/json/ne-press.json", timeout=90, headers={"User-Agent": "research-script/1.0"})
        rows = [{"when": pd.Timestamp(x["d"]), "link": x["l"], "money": float(x.get("pt") == "Monetary Policy"),
                 "routine": float(any(k.lower() in html.unescape(str(x.get("t", ""))).lower() for k in ROUTINE))}
                for x in json.loads(r.content.decode("utf-8-sig")) if isinstance(x, dict) and x.get("d") and x.get("l")]
    except Exception:
        rows = []
    if not rows:
        return pd.DataFrame()
    D = pd.DataFrame(rows)
    if PRESS_PATH.exists():
        D = pd.concat([pd.read_parquet(PRESS_PATH), D])
    D = D.drop_duplicates("link", keep="last").sort_values("when").reset_index(drop=True)
    PRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    D.to_parquet(PRESS_PATH)
    return D


if __name__ == "__main__":
    print("⬇️  daily US rates and fear index from FRED", flush=True)
    D = download()
    print(f"💾 saved {PATH}  ({len(D):,} days)")
    W = download_wiki()
    print(f"📖 wikipedia readers: {len(W):,} days" if len(W) else "📖 wikipedia readers: could not be downloaded here")
    C = download_cousins()
    print(f"🥈 gold's cousins: {len(C):,} days" if len(C) else "🥈 gold's cousins: could not be downloaded here")
    E = download_cousins(EXPECTED, EXPECTED_PATH)
    print(f"🔭 expected Fed rate: {len(E):,} days" if len(E) else "🔭 expected Fed rate: could not be downloaded here")
    M = download_fed_minutes()
    print(f"🗒️  Fed minutes: {len(M):,} release days" if len(M) else "🗒️  Fed minutes: could not be downloaded here")
    P = download_fed_speeches()
    print(f"🎙️  Fed speeches: {len(P):,} speeches" if len(P) else "🎙️  Fed speeches: could not be downloaded here")
    T = download_fed_testimony()
    print(f"🏛️  Fed testimony: {len(T):,} hearings" if len(T) else "🏛️  Fed testimony: could not be downloaded here")
    R = download_fed_press()
    print(f"📣 Fed press releases: {len(R):,}" if len(R) else "📣 Fed press releases: could not be downloaded here")
    W2 = download_wiki(WIKI_WORLD, WIKI_WORLD_PATH)
    print(f"🌍 Wikipedia world-trouble pages: {W2.shape[1]} pages, {len(W2):,} days" if len(W2) else "🌍 Wikipedia world-trouble pages: could not be downloaded here")
    from .idea_lab import FOMC
    F = download_fed_words(FOMC)
    print(f"🏛️  Fed statements: {len(F):,} meetings" if len(F) else "🏛️  Fed statements: could not be downloaded here")
    T = download_tone()
    print(f"📰 news tone: {len(T):,} days" if len(T) else "📰 news tone: could not be downloaded here (inputs that need it are skipped)")
