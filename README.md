# 📈 TradyMe

> **Educational project, not financial advice. Paper trading only by default.**

**An intraday trading assistant for crypto, gold and forex, powered by machine learning.**
It predicts whether price goes up or down, puts BUY ▲ / SELL ▼ arrows on the chart, shows where price
went after similar past patterns, and lets you practise trades with paper money in a TradingView-style screen.

**Markets:** Bitcoin, Ethereum, Solana, XRP · Gold · EUR/USD, GBP/USD, USD/JPY
**Candle sizes:** 5 min, 10 min, 15 min, 30 min, 1 hour, 3 hours
**Built with:** Python, FastAPI, scikit-learn, and [Claude Code](https://claude.com/claude-code) as the coding assistant

> ⚠️ TradyMe gives *predictions with honest odds*, not guarantees. Start with 📝 Paper mode. Never trade money you can't afford to lose.

---

## ✨ What it does

| Feature | What you see |
|---|---|
| 🧠 **Prediction model** | A gradient-boosting model per kind of market (crypto, gold, forex). It looks at support / resistance zones and well-known candle patterns (plus one momentum input for crypto), learns from about 10 years of candles (less for newer markets) and gives "up X% / down Y%" for the next few candles or hours. |
| ▲▼ **Chart arrows** | Up/down arrows on the chart for every market and candle size. Big arrows with a % mean the model is sure. A live right/wrong score is shown on the chart. |
| 🔮 **Look-alike forecast** | Finds the most similar moments in history and draws the range price moved in afterwards (likely band, wide band, middle path), compared against a random-walk baseline. |
| 🎯 **Trade plan** | Stop-loss and 3 targets as prices, each with "how often this was reached before". |
| 📐 **Patterns before they finish** | Double top/bottom, head & shoulders, triangles and wedges, flagged while still forming, with "BUY above / SELL below this line". |
| 📊 **TradingView-style chart** | Indicators (EMA, SMA, Bollinger, VWAP, Supertrend, Donchian, RSI, MACD, Stochastic, ATR, volume), a drawing-tool strip (lines, zones, Fibonacci, text, ruler, buy / sell trade boxes with risk/reward, magnet, lock), full screen, dark/light themes. |
| 📝 **Paper trading** | BUY or SELL any time. Drag stop/target lines on the chart before and after opening a trade, run several trades at once, close with ✕. Live prices from OANDA or the forming candle. |
| 🤖 **Auto-trader** | Optional: opens and closes paper trades by itself from the predictions, with stop/target rules. |
| 🧭 **Strategies button** | Switch on a rule-based strategy and its BUY / SELL arrows appear on the chart. First one: an indecision candle at a support or resistance zone, outside a sideways range. It uses the lines and zones you draw, or finds the zones and ranges itself, and keeps a live scorecard of every signal. |
| 🧪 **Backtests** | Many strategies (trend, reversal, breakout, candle and chart patterns) tested fairly year by year, with fees. |
| 🛡️ **Safety** | Risk per trade, optional daily target / max loss, STOP ALL button, intraday close at your day-end time. |

---

## 📏 How it is tested

- **Unseen data only.** The model learns from past years and is scored on the most recent period, which is
  never used for learning or for choosing anything.
- **Many situations.** Every model and strategy is also checked across different months, weekdays, trading
  sessions, and calm and wild markets, not just on average. Not all of them pass.
- **Real costs.** Strategies are replayed over years of candles with fees and slippage included, year by year.
- **Honest about failures.** Ideas that do not improve results on unseen data are dropped.

Prediction accuracy is **not** trading profit: a model can be right more often than wrong and still lose money
after costs.

**Latest result (December 2026, 1-hour and 3-hour candles, calls the model is at least 55% sure of):**

| Market | Unseen 2026 | Walk-forward over 12 years (2015 to 2026) |
|---|---|---|
| Crypto | about 54.6% (was 52.5% before the last change) | 54.5%, above a coin flip in 9 of 12 years; strong 2015 to 2018, weak since 2019 |
| Gold | about 52% | 51.3%, above a coin flip in 8 of 12 years: not a steady edge |
| Forex | about 53% | 50.0%: a coin flip |

The 2026 numbers are averages over many separate training runs, not one lucky run. The walk-forward test
(`research/half_years.py`) studies everything before July of each year and predicts July to December of that year.
It showed that the gold and forex numbers on 2025 and 2026 came from a good stretch, so chart inputs alone are not
enough for those two markets. On 5 to 30 minute candles every market is close to a coin flip. With fees and slippage
included, these predictions have **not** made money as trades yet.

**What has been tried to improve it:** an automatic tester (`research/idea_lab.py`, run daily by
`research/auto_lab.py`) adds one new input at a time to the model and scores it on two unseen years (2025 and 2026),
several training runs each. More than 40 ideas have been tested this way on gold, forex and crypto: chart patterns,
candle patterns, RSI, MACD, Bollinger bands, VWAP, futures positions, the dollar's strength, scheduled news times,
interest rates and news-based indexes. (Each input of an earlier 123-input model also got one quick check.)
Most make no real difference. Two changes held up for crypto and are in the model: leaving out
history before September 2017, and one momentum input (price change over 12 candles), found by a step-by-step search
over every pair of the 24 best inputs (`research/combine.py`). Eleven kinds of model (gradient boosting, random forest,
extra trees, logistic regression, a neural network, blends and more careful set-ups) come out about equal once
each is scored on the same number of calls. Every result is logged in [`docs/IDEA_LOG.md`](docs/IDEA_LOG.md).

**What the same pipeline predicts well:** asked "will the next 4 candles move more than usual?" instead of
"up or down?", a model is right about 70% of the time on unseen 2026 data, and about 80% when it is very sure
(`research/size_model.py`). So the pipeline is sound; direction is the hard part.

Numbers change as testing continues; run the scripts in `research/` to measure them yourself.

---

## 🚀 Run it on your laptop (about 5 minutes)

You need **Python 3.10 or newer** ([python.org/downloads](https://www.python.org/downloads/)).

```bash
git clone https://github.com/Rahulkulkarni2002/TradyMe.git
cd TradyMe
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

Your browser opens **http://localhost:8000**. Stop with **Ctrl + C**.
The version you're running is shown at the bottom right (and at `/api/debug`).

### Train the models for gold and forex
Crypto models come with the project. For gold and forex, download the history and train on your own computer
(a free OANDA practice token in `.env` gives the best data):

```bash
python download_history.py --only forex
python train_models.py
```

Restart TradyMe afterwards and the new models are used automatically.

## 🔌 Connect Alpaca (💰 Live mode, crypto)

TradyMe can send real orders to your **Alpaca** account. Start with Alpaca's **paper** account (fake money):
the orders go through Alpaca's real system, so you test everything safely.

1. Log in at [app.alpaca.markets](https://app.alpaca.markets) and switch to your **Paper** account (top-left).
2. Find **API Keys** → **Generate New Keys**. Copy the **Key** and the **Secret** (the secret is shown only once).
3. In the TradyMe folder, make your private settings file:
   ```bash
   cp .env.example .env
   ```
   Open `.env` in any text editor and paste the keys:
   ```
   ALPACA_API_KEY=your-key-here
   ALPACA_SECRET_KEY=your-secret-here
   ALPACA_PAPER=true
   ```
4. Restart TradyMe (Ctrl+C, then `python run.py`) → switch to **💰 Live**. The orange banner and
   ⚙️ Settings → *Broker connection* show ✅ when it's connected.

🔒 **Never share your keys**, not with friends and not in a chat. `.env` is in `.gitignore`, so it never goes to GitHub.
If a key leaks, delete it in the Alpaca dashboard and generate a new one.

**How Live mode behaves**
- **Crypto only** (BTC, ETH, SOL, XRP). Alpaca doesn't offer forex or gold, so those stay in 📝 Paper.
- **Buy only.** Alpaca crypto is spot, so you can't bet on a fall. A SELL signal means "don't buy / exit".
- **Max per trade** (Settings, default $100): a live trade never uses more than this.
- **Stops and targets are watched by TradyMe** every 30 s, and it sells at market when one is hit. Alpaca doesn't
  support stop orders attached to crypto buys, so **TradyMe must be running** to protect live trades.
- **Fees:** Alpaca charges a crypto fee (about 0.15–0.25% per side at the start). TradyMe's backtests and paper trades use 0.25%.
- Sold something in the Alpaca app? TradyMe notices and records it in the memory pad.
- 🛑 STOP ALL sells every live position at Alpaca.
- 🤖 Auto mode on Live is locked until you've done **20 paper trades** and ticked the box in Settings.
- **Real money later:** generate keys in your *live* Alpaca account, put them in `.env`, set `ALPACA_PAPER=false`.

### Where the prices come from (all free, no sign-up)
| Market | Source | Notes |
|---|---|---|
| Bitcoin, Ethereum, Solana, XRP | Binance public data | In the US, it switches to Binance.US automatically |
| Gold | OANDA (free practice token) or Yahoo Finance | Yahoo has 5–30 min candles only for the last ~60 days |
| EUR/USD, GBP/USD, USD/JPY, USD/INR | Yahoo Finance | Same limit. Add a free OANDA practice token in `.env` for better forex data |


---

## 🧠 How a prediction is made

1. **Inputs:** for each candle, two kinds of numbers: where the nearest support and resistance zones are (found
   automatically from past swings) and which well-known candle patterns just appeared. Only data available
   *at that moment* is used.
2. **Labels:** did price move up or down by a set size (based on normal volatility) within the next N candles?
3. **Training:** one model per kind of market (crypto, gold, forex), shared across its candle sizes and look-aheads.
4. **Fair testing:** the most recent period is held out completely and used only for the final score.
5. **On the chart:** the model scores every closed candle, so arrows and their right/wrong score are shown live.

---

## 🗂️ Project layout

```
run.py                  ← start here
train_models.py         ← train gold/forex models on your computer
download_history.py     ← download 10 years of prices (+ news)
server/                 ← FastAPI web server + SQLite
  app.py                  API + background auto-trader
  verdict.py              loads the models, chart arrows, trade plan
  account.py              paper + live accounts, stops, targets, live prices
engine/                 ← the trading brain
  analysis.py             pre-scan, confidence, trap check, trade plan
  analogs.py              look-alike forecast
  strategies/             the strategies, incl. chart patterns
  data/                   Binance, OANDA (incl. live stream), Yahoo, futures
  backtest/  risk/  execution/
research/               ← features, labels, model training, fair experiments, saved models
web/                    ← the website (HTML/CSS/JS, TradingView Lightweight Charts)
pine/                   ← TradingView Pine Script version of a strategy
tests/                  ← automated tests:  python -m pytest -q
```

---

## 🚧 Status

Working version done: prediction model, charts, paper trading, auto-trader, backtests, safety settings.
Now improving: prediction accuracy first (new inputs are tested every day), strategies after that.

---

Charts by [TradingView Lightweight Charts™](https://www.tradingview.com/) (Apache-2.0, bundled in `web/vendor/`).
