# Quantum-Inspired RL Agent — Validated on Real-World Data

A reinforcement learning agent (`MetaReinforcementLearner`) built from scratch and
tested the hard way: against random-policy controls, on held-out data it never
trained on, in two different real-world domains — including one where it failed,
and the experiments were designed to catch that.

## Results at a glance

**Experiment 1 — Home battery management on real solar data: PASSED**

Trained on 29 days of real solar plant output (Kaggle), evaluated greedy
(no learning, no exploration) on 5 held-out days it never saw:

| Policy            | Reward | $/day  | Daily goals hit |
|-------------------|--------|--------|-----------------|
| Random (control)  | 35.28  | -$1.25 | 1/15            |
| **Trained agent** | **48.93** | **+$0.90** | **15/15** |
| Hand-coded expert | 51.76  | +$2.94 | 14/15           |

The agent flipped the economics from losing $1.25/day to earning $0.90/day on
unseen days, kept the battery in its health band every single day, and discovered
on its own that grid charging loses money (2,084 grid-charge actions vs 14,930
discharges across training — no rule told it that).

**Experiment 2 — Stock trading (SPY, paper only): FAILED, by design detection**

Trained on 2016–2022 daily data, tested greedy on 2023–2026 (876 unseen days):

| Policy            | Total return | Max drawdown | Trades |
|-------------------|--------------|--------------|--------|
| Buy-and-hold      | +95.48%      | 19.00%       | 1      |
| Random (control)  | -46.02%      | 49.85%       | 586    |
| Trained agent     | -17.24%      | 30.04%       | 291    |

Training performance exploded (+156% windows) while held-out performance
collapsed — the classic fingerprint of overfitting to market noise. The agent
beat random but lost to buy-and-hold by 112.71 points.

**Why the failure is in this README:** the same agent, same code, and same
methodology produced generalization in a domain with learnable structure
(solar physics) and overfitting in a domain without one (daily price action).
A validation pipeline that can't produce a negative result can't be trusted
to produce a positive one.

## The agent

`asi_nature_system_v3.py` — Double DQN with experience replay, prioritized
memories, an intrinsic curiosity bonus, periodic memory pruning, and
per-train-step epsilon decay. Originally built for a quantum-circuit-inspired
game environment (superposition / entangle / phase actions), then transferred
unchanged to both real-world environments.

## The environments

- `solar_battery_env.py` — 13.5 kWh home battery + 5 kW solar, driven by real
  15-minute plant data. Time-of-use pricing ($0.40 peak / $0.15 off-peak /
  $0.07 feed-in), round-trip efficiency, charge-rate limits, a safety monitor,
  and a 3-goal manager (battery health, beat no-battery cost, don't waste solar).
  One episode = one real day. Train/eval day split.
- `solar_eval.py` — held-out evaluation: random vs hand-coded heuristic vs
  trained model on the eval days.
- `market_env.py` — SPY daily bars, flat/long/short actions, 5 bps transaction
  costs, strict walk-forward split (train < 2023-01-01 ≤ test). Controls:
  random policy and buy-and-hold on the identical test period. Paper only.

## Methodology

Every claim in this repo is backed by a control:

1. **Random-policy baselines** run through the identical environment before
   any trained result is accepted.
2. **Held-out evaluation** — trained models are tested greedy (epsilon 0,
   no learning) on data excluded from training.
3. **Raw terminal output only** — results summarized by AI assistants were
   rejected until reproduced in a terminal; output fingerprints (log formats,
   reward ceilings) were used to detect fabricated runs.
4. **Failure analysis** — an under-trained run was diagnosed via exact epsilon
   math (e^(-0.0004 × train_steps)) before the final results were produced.

## Data

Solar: [Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data)
— download and pass `--data-dir`. Market: SPY daily closes, auto-downloaded.

## Running

```
solar: control, training, held-out eval
python3 solar_battery_env.py --data-dir ./archive --plant 2 --baseline
python3 solar_battery_env.py --data-dir ./archive --plant 2 --episodes 400
python3 solar_eval.py --data-dir ./archive --plant 2

market: benchmarks, then full experiment (paper only)
python3 market_env.py --baseline
python3 market_env.py
```

## Honest limitations

DQN-family methods, small discrete action spaces, simulated demand profile,
single-seed results, 34 days of solar data. The trading result is a negative
finding, not a strategy. Nothing here is financial advice.
