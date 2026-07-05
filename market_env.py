"""market_env.py -- RL stock trading experiment. PAPER ONLY, no real money.

Hypothesis under test: can the agent beat BUY-AND-HOLD on years it
never trained on? (Beating random is easy; buy-and-hold is the bar.)

Design:
  data     : SPY daily closes (auto-downloaded from stooq.com, cached)
  train    : 2015-01-01 .. 2022-12-31   (random 90-day windows)
  test     : 2023-01-01 .. today        (single greedy pass, no learning)
  state    : last 5 daily returns, 10d momentum, 10d volatility,
             price vs 50d SMA, current position          (9 dims)
  actions  : flat / long / short                          (3)
  reward   : position * next-day return(%) - 0.05% per position change
  controls : random policy and buy-and-hold on the SAME test period

Usage:
  python3 market_env.py                     # download data + full run
  python3 market_env.py --csv spy_us.csv    # use local csv
  python3 market_env.py --baseline          # random control only, no TF
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import requests

TRAIN_START = "2015-01-01"
TEST_START = "2023-01-01"
COST_PCT = 0.05          # percent charged per unit position change (5 bps)
WINDOW = 90              # training episode length in trading days
STATE_SIZE = 9
ACTIONS = ["flat", "long", "short"]
POS = {0: 0, 1: 1, 2: -1}


# ------------------------------------------------------------------ data
def load_prices(csv=None, symbol="spy.us"):
    cache = f"{symbol.replace('.', '_')}.csv"
    yahoo_symbol = "SPY" if symbol.lower() in {"spy", "spy.us"} else symbol

    def _read_frame(path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        df.columns = [str(c).strip() for c in df.columns]
        lower_map = {c.lower(): c for c in df.columns}
        if "date" in lower_map:
            df = df.rename(columns={lower_map["date"]: "Date"})
        if "close" in lower_map:
            df = df.rename(columns={lower_map["close"]: "Close"})
        return df

    if csv and os.path.exists(csv):
        df = _read_frame(csv)
    elif os.path.exists(cache):
        print(f"Using cached {cache}")
        df = _read_frame(cache)
        if "Date" not in df.columns or "Close" not in df.columns:
            print(f"Cached {cache} is invalid; redownloading...")
            os.remove(cache)
            df = None
        else:
            df = df[["Date", "Close"]].copy()
    else:
        df = None

    if df is None:
        df = None
        print(f"Downloading {symbol} daily data from Yahoo Finance ...")
        last_error = None
        for range_arg in ("10y", "5y", "max"):
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}?interval=1d&range={range_arg}"
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                r.raise_for_status()
                payload = r.json()["chart"]["result"][0]
                ts = pd.to_datetime(payload["timestamp"], unit="s")
                closes = payload["indicators"]["quote"][0]["close"]
                df = pd.DataFrame({"Date": ts, "Close": closes})
                df = df.dropna(subset=["Close"]).reset_index(drop=True)
                if len(df) >= 500:
                    break
                last_error = ValueError(f"only {len(df)} rows for range={range_arg}")
            except Exception as exc:
                last_error = exc
        if df is None or len(df) < 500:
            raise SystemExit(f"Not enough price data -- {last_error}")
        df.to_csv(cache, index=False)
        print(f"Saved to {cache}")

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df = df[df["Date"] >= TRAIN_START].reset_index(drop=True)
    df["ret"] = df["Close"].pct_change().fillna(0.0) * 100.0
    df["sma50"] = df["Close"].rolling(50).mean()
    df = df.dropna().reset_index(drop=True)
    if len(df) < 500:
        print(f"Cached data was too short after filtering; redownloading...")
        if os.path.exists(cache):
            os.remove(cache)
        return load_prices(csv=csv, symbol=symbol)
    return df


# ------------------------------------------------------------------ env
class MarketEnv:
    """One step = one trading day. Acting on day i earns day i+1's return."""

    def __init__(self, df, seed=0):
        self.df = df
        self.rng = random.Random(seed)
        self.ret = df["ret"].values                    # raw daily %, for PnL
        r = np.nan_to_num(df["ret"].values)
        self.f_r = np.clip(r / 2.0, -3, 3)
        self.f_mom = np.clip(np.nan_to_num(
            pd.Series(r).rolling(10).sum().values) / 10.0, -3, 3)
        self.f_vol = np.clip(np.nan_to_num(
            pd.Series(r).rolling(10).std().values) / 2.0, 0, 3)
        self.f_sma = np.clip(np.nan_to_num(
            (df["Close"] / df["sma50"] - 1.0).values) * 10.0, -3, 3)
        self.test_lo = int(df.index[df["Date"] >= TEST_START][0])
        self.train_hi = self.test_lo - 1
        self.hi = len(df) - 1

    def state(self, i, pos):
        return np.array([self.f_r[i - 4], self.f_r[i - 3], self.f_r[i - 2],
                         self.f_r[i - 1], self.f_r[i], self.f_mom[i],
                         self.f_vol[i], self.f_sma[i], float(pos)],
                        dtype=np.float32)

    def reset_train(self):
        self.i = self.rng.randint(10, self.train_hi - WINDOW - 1)
        self.end = self.i + WINDOW
        self.pos = 0
        return self.state(self.i, self.pos)

    def step(self, action):
        new_pos = POS[action]
        cost = COST_PCT * abs(new_pos - self.pos)
        self.pos = new_pos
        self.i += 1
        reward = self.pos * self.ret[self.i] - cost     # net % for the day
        done = self.i >= self.end
        return self.state(self.i, self.pos), float(reward), done


# ------------------------------------------------------------------ agent
def make_agent(state_size, action_size):
    try:
        from asi_nature_system_v3 import MetaReinforcementLearner
        print("Agent: MetaReinforcementLearner imported from asi_nature_system_v3")
        return MetaReinforcementLearner(state_size, action_size)
    except Exception as exc:
        print(f"(v3 import failed: {exc}) -> using fallback DQN")
        return _FallbackDQN(state_size, action_size)


class _FallbackDQN:
    def __init__(self, state_size, action_size):
        import tensorflow as tf
        self.tf = tf
        self.state_size, self.action_size = state_size, action_size
        self.memory = []
        self.gamma = 0.90
        self.epsilon, self.eps_min, self.decay = 1.0, 0.05, 0.00045
        self.train_steps = 0
        self.model = self._build()
        self.target = self._build()
        self.target.set_weights(self.model.get_weights())

    def _build(self):
        tf = self.tf
        m = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(self.action_size, activation="linear")])
        m.compile(loss=tf.keras.losses.Huber(),
                  optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0))
        return m

    def remember(self, s, a, r, ns, done):
        self.memory.append((s, a, r, ns, done))
        if len(self.memory) > 50000:
            self.memory.pop(0)

    def act(self, state, force_random=False):
        if force_random or random.random() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        q = self.model(state.reshape(1, -1), training=False).numpy()
        return int(np.argmax(q[0]))

    def replay(self, batch):
        if len(self.memory) < batch:
            return
        mb = random.sample(self.memory, batch)
        s = np.array([m[0] for m in mb]); a = np.array([m[1] for m in mb])
        r = np.array([m[2] for m in mb]); ns = np.array([m[3] for m in mb])
        d = np.array([m[4] for m in mb], dtype=float)
        best = np.argmax(self.model(ns, training=False).numpy(), axis=1)
        q_t = self.target(ns, training=False).numpy()
        tgt = r + self.gamma * q_t[np.arange(batch), best] * (1 - d)
        q = self.model(s, training=False).numpy()
        q[np.arange(batch), a] = tgt
        self.model.fit(s, q, epochs=1, verbose=0)
        self.train_steps += 1
        self.epsilon = max(self.eps_min,
                           float(np.exp(-self.decay * self.train_steps)))
        if self.train_steps % 10 == 0:
            self.target.set_weights(self.model.get_weights())


# ------------------------------------------------------------------ scoring
def equity_curve(rets_pct, positions):
    eq, curve, prev, trades = 1.0, [], 0, 0
    for r, p in zip(rets_pct, positions):
        cost = COST_PCT * abs(p - prev)
        if p != prev:
            trades += 1
        eq *= 1.0 + (p * r - cost) / 100.0
        curve.append(eq)
        prev = p
    curve = np.array(curve)
    peak = np.maximum.accumulate(curve)
    mdd = float(np.max(1.0 - curve / peak)) * 100.0
    return (curve[-1] - 1.0) * 100.0, mdd, trades, curve


def test_positions(env, choose):
    """Walk the held-out period once; choose(state) -> action."""
    positions, pos = [], 0
    for i in range(env.test_lo, env.hi):
        a = choose(env.state(i, pos))
        pos = POS[a]
        positions.append(pos)
    rets = env.ret[env.test_lo + 1: env.hi + 1]
    return rets, positions


# ------------------------------------------------------------------ run
def run(args):
    print("=== PAPER TRADING SIMULATION -- historical data, no real money ===")
    df = load_prices(args.csv)
    env = MarketEnv(df, seed=args.seed)
    d0, d1 = df["Date"].iloc[0].date(), df["Date"].iloc[env.train_hi].date()
    t0, t1 = df["Date"].iloc[env.test_lo].date(), df["Date"].iloc[-1].date()
    print(f"Train: {d0} .. {d1} ({env.train_hi + 1} days) | "
          f"Test: {t0} .. {t1} ({env.hi - env.test_lo} days)")

    rng = random.Random(args.seed)
    results = {}

    # -- benchmarks on the held-out period
    rets, bh_pos = test_positions(env, lambda s: 1)          # always long
    results["buy-and-hold"] = equity_curve(rets, bh_pos)
    rets, rnd_pos = test_positions(
        env, lambda s: rng.randint(0, len(ACTIONS) - 1))
    results["random"] = equity_curve(rets, rnd_pos)

    rewards, agent = [], None
    if not args.baseline:
        agent = make_agent(STATE_SIZE, len(ACTIONS))
        for ep in range(1, args.episodes + 1):
            state = env.reset_train()
            total, done, step = 0.0, False, 0
            while not done:
                action = agent.act(state)
                next_state, reward, done = env.step(action)
                agent.remember(state, action, reward, next_state, done)
                step += 1
                if step % 4 == 0:
                    agent.replay(args.batch_size)
                state = next_state
                total += reward
            rewards.append(total)
            if ep == 1 or ep % 10 == 0:
                print(f"Ep {ep:4d} | window pnl {total:+7.2f}% | "
                      f"eps {agent.epsilon:.3f}", flush=True)

        def greedy(s):
            q = agent.model(s.reshape(1, -1), training=False).numpy()
            return int(np.argmax(q[0]))

        rets, ag_pos = test_positions(env, greedy)
        results["trained"] = equity_curve(rets, ag_pos)

    print(f"\n----- Held-Out Test {t0} .. {t1} -----")
    print(f"{'policy':13s} {'total return':>13s} {'max drawdown':>13s} "
          f"{'trades':>7s}")
    for k, (tot, mdd, trades, _) in results.items():
        print(f"{k:13s} {tot:+12.2f}% {mdd:12.2f}% {trades:7d}")
    print("--------------------------------------------")
    if "trained" in results:
        edge = results["trained"][0] - results["buy-and-hold"][0]
        print(f"Agent vs buy-and-hold: {edge:+.2f} percentage points "
              f"({'BEAT' if edge > 0 else 'LOST TO'} the index)")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("Market RL -- PAPER simulation (SPY)")
        if rewards:
            ax[0].plot(rewards, alpha=0.4)
            if len(rewards) >= 20:
                ax[0].plot(pd.Series(rewards).rolling(20).mean(), "r", lw=2)
        ax[0].set_title("Training: 90-day window PnL (%)")
        dates = df["Date"].iloc[env.test_lo + 1: env.hi + 1]
        for k, (_, _, _, curve) in results.items():
            ax[1].plot(dates, curve, label=k)
        ax[1].legend(); ax[1].set_title("Held-out equity (1.0 = start)")
        fig.autofmt_xdate(); fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "market_metrics.png")
        fig.savefig(out, dpi=120)
        print(f"Plot saved to {out}")

    if agent is not None and hasattr(agent, "model"):
        try:
            agent.model.save("market_model.keras")
            print("Model saved to market_model.keras")
        except Exception as exc:
            print(f"(model save skipped: {exc})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None)
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", action="store_true",
                   help="benchmarks only (random + buy-and-hold), no TF")
    p.add_argument("--no-plot", action="store_true")
    run(p.parse_known_args()[0])