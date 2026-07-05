# solar_battery_env.py
# Real-world environment for Jaquayvius's ASI Nature System v3 agent.
#
# Replaces the quantum-inspired simulation with REAL solar plant data
# (Kaggle: "Solar Power Generation Data" — 34 days, 15-min intervals).
# The agent's job: manage a home battery attached to a solar array.
#   - keep the battery in a healthy charge band (your "energy near 50" logic)
#   - save money vs. having no battery (buy low, use stored power at peak)
#   - waste as little solar as possible
#
# Your architecture is preserved:
#   MetaReinforcementLearner  -> imported straight from asi_nature_system_v3
#   SafetyMonitor             -> now blocks real battery-damaging actions
#   GoalManager               -> real goals (healthy band, beat baseline, low waste)
#   6 actions, 8-dim state    -> same shapes as v3, so the same brain plugs in
#
# Usage:
#   python solar_battery_env.py --random  --episodes 20      # no-TF smoke test
#   python solar_battery_env.py --baseline --episodes 100    # random-policy control
#   python solar_battery_env.py --episodes 400               # train the DQN
#   python solar_battery_env.py --plant 2 --episodes 400     # use Plant 2 data
#
# Put the 4 Kaggle CSVs in the same folder (or pass --data-dir).

import argparse
import os
import random
from collections import deque
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
DT_HOURS = 0.25                 # 15-minute interval
BATTERY_KWH = 13.5              # Powerwall-class home battery
RATE_KW = 3.3                   # normal charge/discharge rate
FAST_RATE_KW = 5.0              # aggressive charge rate
EFF = 0.96                      # one-way charge/discharge efficiency
SOLAR_MAX_KW = 5.0              # plant output rescaled to a 5 kW home array

PRICE_PEAK = 0.40               # $/kWh, 17:00-21:00
PRICE_OFFPEAK = 0.15            # $/kWh otherwise
FEED_IN = 0.07                  # $/kWh paid for exported solar

ACTIONS = ["hold", "charge_solar", "discharge", "sell_surplus",
           "grid_charge", "fast_charge"]          # 6 actions, like v3


# ---------------------------------------------------------------- data
def _parse_datetime(col: pd.Series) -> pd.Series:
    """Plant 1 generation uses '15-05-2020 00:00'; everything else is ISO."""
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M"):
        try:
            return pd.to_datetime(col, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(col, dayfirst=True)


def load_plant(data_dir: str, plant: int) -> pd.DataFrame:
    gen = pd.read_csv(os.path.join(data_dir, f"Plant_{plant}_Generation_Data.csv"))
    wx = pd.read_csv(os.path.join(data_dir, f"Plant_{plant}_Weather_Sensor_Data.csv"))

    gen["DATE_TIME"] = _parse_datetime(gen["DATE_TIME"])
    wx["DATE_TIME"] = _parse_datetime(wx["DATE_TIME"])

    # sum AC output across all inverters -> plant power per interval
    plant_kw = gen.groupby("DATE_TIME")["AC_POWER"].sum().rename("plant_ac_kw")
    wx = wx.set_index("DATE_TIME")[["AMBIENT_TEMPERATURE",
                                    "MODULE_TEMPERATURE", "IRRADIATION"]]
    df = pd.concat([plant_kw, wx], axis=1, join="inner").sort_index()

    # rescale plant output to a 5 kW rooftop system
    df["solar_kw"] = df["plant_ac_kw"] / df["plant_ac_kw"].max() * SOLAR_MAX_KW
    df["date"] = df.index.date
    df["hour"] = df.index.hour + df.index.minute / 60.0

    # keep only reasonably complete days (>= 90 of 96 intervals)
    counts = df.groupby("date")["solar_kw"].count()
    good_days = counts[counts >= 90].index
    df = df[df["date"].isin(good_days)]
    return df


def household_demand_kw(hour: float, rng: np.random.Generator) -> float:
    """Synthetic but realistic home load: morning + evening peaks."""
    base = 0.30
    morning = 1.3 * np.exp(-((hour - 7.5) ** 2) / 2.0)
    evening = 2.4 * np.exp(-((hour - 19.0) ** 2) / 3.5)
    noise = rng.normal(0, 0.08)
    return float(max(0.1, base + morning + evening + noise))


def price_at(hour: float) -> float:
    return PRICE_PEAK if 17.0 <= hour < 21.0 else PRICE_OFFPEAK


# ---------------------------------------------------------------- your modules
class SafetyMonitor:
    """Same role as in v3 — but now it protects a (simulated) real battery."""

    def __init__(self):
        self.violations = 0

    def filter_action(self, action: int, soc: float) -> int:
        if soc <= 5.0 and action == 2:            # nearly empty: no discharge
            self.violations += 1
            return 0
        if soc >= 98.0 and action in (1, 4, 5):   # nearly full: no charging
            self.violations += 1
            return 3                              # sell instead
        return action


class GoalManager:
    """Real-world goals, verified against measured episode outcomes."""

    GOALS = ("Healthy charge band (20-90%)",
             "Beat no-battery baseline cost",
             "Waste <10% of solar")

    def __init__(self):
        self.achievements = 0

    def check(self, ep: Dict) -> int:
        hit = 0
        if ep["soc_in_band_frac"] >= 0.8:
            hit += 1
        if ep["cost"] < ep["baseline_cost"]:
            hit += 1
        if ep["solar_wasted_kwh"] <= 0.10 * max(ep["solar_kwh"], 1e-6):
            hit += 1
        self.achievements += hit
        return hit


# ---------------------------------------------------------------- environment
class SolarBatteryEnv:
    """One episode = one real day of plant data, 96 steps of 15 minutes."""

    STATE_SIZE = 8
    ACTION_SIZE = 6

    def __init__(self, df: pd.DataFrame, eval_mode: bool = False, seed: int = 0):
        self.days = sorted(df["date"].unique())
        n_eval = max(3, len(self.days) // 6)
        self.train_days = self.days[:-n_eval]
        self.eval_days = self.days[-n_eval:]
        self.df = df
        self.eval_mode = eval_mode
        self.rng = np.random.default_rng(seed)
        self.safety = SafetyMonitor()
        self.goals = GoalManager()
        self._eval_ptr = 0

    # -------------------------------------------------- episode control
    def reset(self) -> np.ndarray:
        if self.eval_mode:
            day = self.eval_days[self._eval_ptr % len(self.eval_days)]
            self._eval_ptr += 1
        else:
            day = self.train_days[self.rng.integers(len(self.train_days))]
        self.day_data = self.df[self.df["date"] == day].reset_index()
        self.t = 0
        self.soc = 50.0                       # start mid-band, like v3
        self.ep = dict(cost=0.0, baseline_cost=0.0, solar_kwh=0.0,
                       solar_wasted_kwh=0.0, soc_in_band=0, steps=0)
        return self.get_state()

    # -------------------------------------------------- state (8-dim, like v3)
    def get_state(self) -> np.ndarray:
        row = self.day_data.iloc[min(self.t, len(self.day_data) - 1)]
        hour = row["hour"]
        self._demand = household_demand_kw(hour, self.rng)
        return np.array([
            self.soc / 100.0,
            row["solar_kw"] / SOLAR_MAX_KW,
            self._demand / 5.0,
            min(row["IRRADIATION"] / 1.2, 1.0),
            row["MODULE_TEMPERATURE"] / 65.0,
            np.sin(2 * np.pi * hour / 24.0),
            np.cos(2 * np.pi * hour / 24.0),
            1.0 if 17.0 <= hour < 21.0 else 0.0,   # peak-price flag
        ], dtype=np.float32)

    # -------------------------------------------------- physics + money
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        row = self.day_data.iloc[self.t]
        hour, solar, demand = row["hour"], float(row["solar_kw"]), self._demand
        price = price_at(hour)
        action = self.safety.filter_action(action, self.soc)

        surplus = max(0.0, solar - demand)         # kW beyond home load
        deficit = max(0.0, demand - solar)         # kW the home still needs
        buy_kwh = sell_kwh = charged = discharged = wasted = 0.0
        dt = DT_HOURS
        headroom = (100.0 - self.soc) / 100.0 * BATTERY_KWH
        available = self.soc / 100.0 * BATTERY_KWH

        if action == 0:                            # hold
            wasted = surplus * dt
            buy_kwh = deficit * dt
        elif action == 1:                          # charge from solar surplus
            charged = min(surplus * dt, RATE_KW * dt, headroom / EFF)
            wasted = surplus * dt - charged
            buy_kwh = deficit * dt
        elif action == 2:                          # discharge to cover deficit
            discharged = min(deficit * dt / EFF, RATE_KW * dt, available)
            buy_kwh = max(0.0, deficit * dt - discharged * EFF)
            sell_kwh = surplus * dt
        elif action == 3:                          # sell all surplus
            sell_kwh = surplus * dt
            buy_kwh = deficit * dt
        elif action == 4:                          # charge from surplus + grid
            charged = min(RATE_KW * dt, headroom / EFF)
            grid_part = max(0.0, charged - surplus * dt)
            wasted = max(0.0, surplus * dt - charged)
            buy_kwh = deficit * dt + grid_part
        else:                                      # 5: fast charge
            charged = min(FAST_RATE_KW * dt, headroom / EFF)
            grid_part = max(0.0, charged - surplus * dt)
            wasted = max(0.0, surplus * dt - charged)
            buy_kwh = deficit * dt + grid_part

        self.soc = float(np.clip(
            self.soc + (charged * EFF - discharged) / BATTERY_KWH * 100.0, 0, 100))

        cost = buy_kwh * price - sell_kwh * FEED_IN
        baseline = deficit * dt * price - surplus * dt * FEED_IN  # solar, no battery

        # ---------------- reward: same convex-combination style as v3
        econ = np.clip((baseline - cost) / 0.35, -1.0, 1.0)
        band = 1.0 if 20.0 <= self.soc <= 90.0 else \
            max(0.0, 1.0 - (min(abs(self.soc - 20), abs(self.soc - 90)) / 20.0))
        solar_step = solar * dt
        used_frac = 1.0 - (wasted / solar_step) if solar_step > 1e-6 else 1.0
        reward = 0.5 * econ + 0.3 * band + 0.2 * used_frac

        # ---------------- episode bookkeeping
        e = self.ep
        e["cost"] += cost
        e["baseline_cost"] += baseline
        e["solar_kwh"] += solar_step
        e["solar_wasted_kwh"] += wasted
        e["soc_in_band"] += int(20.0 <= self.soc <= 90.0)
        e["steps"] += 1

        self.t += 1
        done = self.t >= len(self.day_data)
        if done:
            e["soc_in_band_frac"] = e["soc_in_band"] / max(e["steps"], 1)
        return self.get_state(), float(reward), done


# ---------------------------------------------------------------- agent import
def make_agent(state_size: int, action_size: int):
    """Use YOUR v3 brain if the file is next to this one; else a built-in twin."""
    try:
        from asi_nature_system_v3 import MetaReinforcementLearner
        print("Agent: MetaReinforcementLearner imported from asi_nature_system_v3")
        return MetaReinforcementLearner(state_size, action_size)
    except Exception as exc:
        print(f"(couldn't import v3 agent: {exc} — using built-in DQN twin)")
        return _FallbackDQN(state_size, action_size)


class _FallbackDQN:
    """Minimal Double-DQN with the same hyperparameters as v3."""

    def __init__(self, state_size, action_size):
        import tensorflow as tf
        self.tf = tf
        self.state_size, self.action_size = state_size, action_size
        self.memory = deque(maxlen=10000)
        self.gamma, self.epsilon = 0.95, 1.0
        self.eps_min, self.decay = 0.05, 0.0004
        self.train_steps = 0
        self.model = self._net()
        self.target = self._net()
        self.target.set_weights(self.model.get_weights())

    def _net(self):
        tf = self.tf
        m = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(self.state_size,)),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(self.action_size, activation="linear")])
        m.compile(loss=tf.keras.losses.Huber(),
                  optimizer=tf.keras.optimizers.Adam(1e-3, clipnorm=1.0))
        return m

    def remember(self, s, a, r, ns, d):
        self.memory.append((s, a, r, ns, d))

    def act(self, state, force_random=False):
        if force_random or random.random() <= self.epsilon:
            return random.randint(0, self.action_size - 1)
        q = self.model(state.reshape(1, -1), training=False).numpy()
        return int(np.argmax(q[0]))

    def intrinsic_reward(self, s, ns):
        return float(min(0.01 * np.linalg.norm(ns - s), 0.1))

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
        self.epsilon = max(self.eps_min, np.exp(-self.decay * self.train_steps * 96))
        if self.train_steps % 10 == 0:
            self.target.set_weights(self.model.get_weights())


# ---------------------------------------------------------------- training
def run(args):
    df = load_plant(args.data_dir, args.plant)
    env = SolarBatteryEnv(df, seed=args.seed)
    print(f"Plant {args.plant}: {len(env.days)} usable days "
          f"({len(env.train_days)} train / {len(env.eval_days)} eval), "
          f"{len(df)} intervals")

    random_mode = args.random or args.baseline
    agent = None if random_mode else make_agent(env.STATE_SIZE, env.ACTION_SIZE)

    rewards, costs, baselines, savings = [], [], [], []
    action_counts = np.zeros(env.ACTION_SIZE, dtype=int)

    for episode in range(1, args.episodes + 1):
        state = env.reset()
        total = 0.0
        done = False
        while not done:
            if random_mode:
                action = random.randint(0, env.ACTION_SIZE - 1)
            else:
                action = agent.act(state)
            next_state, reward, done = env.step(action)
            if not random_mode:
                reward += agent.intrinsic_reward(state, next_state)
                agent.remember(state, action, reward, next_state, done)
                if env.ep["steps"] % 4 == 0:
                    agent.replay(args.batch_size)
            action_counts[action] += 1
            state = next_state
            total += reward
        if not random_mode:
            agent.replay(args.batch_size)

        goals_hit = env.goals.check(env.ep)
        rewards.append(total)
        costs.append(env.ep["cost"])
        baselines.append(env.ep["baseline_cost"])
        savings.append(env.ep["baseline_cost"] - env.ep["cost"])

        if episode == 1 or episode % 10 == 0:
            eps = agent.epsilon if agent is not None else 1.0
            print(f"Ep {episode:4d} | reward {total:7.2f} | "
                  f"day cost ${env.ep['cost']:6.2f} vs baseline "
                  f"${env.ep['baseline_cost']:6.2f} | saved "
                  f"${env.ep['baseline_cost'] - env.ep['cost']:5.2f} | "
                  f"eps {eps:.3f} | goals {goals_hit}/3", flush=True)

    # ------------------------------------------------------------ summary
    label = "RANDOM BASELINE" if random_mode else "TRAINED"
    n = min(50, len(rewards))
    print("\n----- Solar Battery Dashboard -----")
    print(f"Mode: {label}")
    print(f"Mean reward first {n} eps: {np.mean(rewards[:n]):.2f}")
    print(f"Mean reward last  {n} eps: {np.mean(rewards[-n:]):.2f}")
    print(f"Mean $ saved/day (last {n}): {np.mean(savings[-n:]):.2f}")
    print(f"Safety interventions: {env.safety.violations}")
    print(f"Goals achieved (lifetime): {env.goals.achievements}")
    print("Action usage:", dict(zip(ACTIONS, action_counts.tolist())))
    print("-----------------------------------")

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 2, figsize=(13, 8))
        fig.suptitle(f"Solar Battery Agent — Plant {args.plant} ({label})")
        ax[0, 0].plot(rewards, alpha=0.4)
        if len(rewards) >= 20:
            ax[0, 0].plot(pd.Series(rewards).rolling(20).mean(), "r", lw=2)
        ax[0, 0].set_title("Episode Reward")
        ax[0, 1].plot(savings, "g", alpha=0.5)
        if len(savings) >= 20:
            ax[0, 1].plot(pd.Series(savings).rolling(20).mean(), "k", lw=2)
        ax[0, 1].axhline(0, color="gray", ls="--")
        ax[0, 1].set_title("$ Saved per Day vs No-Battery Baseline")
        ax[1, 0].plot(costs, label="agent cost", alpha=0.6)
        ax[1, 0].plot(baselines, label="baseline cost", alpha=0.6)
        ax[1, 0].legend(); ax[1, 0].set_title("Daily Electricity Cost ($)")
        ax[1, 1].bar(ACTIONS, action_counts, color="orange")
        ax[1, 1].tick_params(axis="x", rotation=30)
        ax[1, 1].set_title("Action Usage (collapse check)")
        fig.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "solar_battery_metrics.png")
        fig.savefig(out, dpi=120)
        print(f"Plot saved to {out}")

    if agent is not None and hasattr(agent, "model"):
        try:
            agent.model.save("solar_battery_model.keras")
            print("Model saved to solar_battery_model.keras")
        except Exception as exc:
            print(f"(model save skipped: {exc})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=".")
    p.add_argument("--plant", type=int, default=1, choices=(1, 2))
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--random", action="store_true",
                   help="pure random policy, no TensorFlow needed (smoke test)")
    p.add_argument("--baseline", action="store_true",
                   help="alias for --random: the control run")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_known_args()[0]
    run(args)