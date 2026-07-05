"""solar_eval.py -- generalization test on held-out days.

Runs three policies on the eval days the agent NEVER trained on:
  1. random     (control)
  2. heuristic  (hand-coded reference)
  3. trained    (loads solar_battery_model.keras, greedy, no learning)

Save this file in the SAME folder as solar_battery_env.py, then:
  python3 solar_eval.py --data-dir /path/to/archive --plant 2
"""
import argparse
import os
import random

import numpy as np

from solar_battery_env import load_plant, SolarBatteryEnv, ACTIONS


def heuristic_action(s):
    soc, solar, demand, peak = s[0] * 100, s[1] * 5.0, s[2] * 5.0, s[7]
    if peak > 0.5 and soc > 20:
        return ACTIONS.index("discharge")
    if solar > demand and soc < 90:
        return ACTIONS.index("charge_solar")
    if solar > demand:
        return ACTIONS.index("sell_surplus")
    if demand > solar and soc > 25:
        return ACTIONS.index("discharge")
    return ACTIONS.index("hold")


def run_policy(df, name, choose, episodes, seed):
    env = SolarBatteryEnv(df, eval_mode=True, seed=seed)
    rewards, saveds = [], []
    for ep in range(episodes):
        s = env.reset()
        done = False
        total = 0.0
        while not done:
            s, r, done = env.step(choose(s))
            total += r
        saved = env.ep["baseline_cost"] - env.ep["cost"]
        goals = env.goals.check(env.ep)
        rewards.append(total)
        saveds.append(saved)
        print(f"  {name:9s} eval day {ep + 1}: reward {total:6.2f} | "
              f"cost ${env.ep['cost']:5.2f} vs baseline "
              f"${env.ep['baseline_cost']:5.2f} | saved ${saved:5.2f} | "
              f"goals {goals}/3", flush=True)
    mr, ms = float(np.mean(rewards)), float(np.mean(saveds))
    print(f"  {name:9s} MEAN: reward {mr:.2f} | saved ${ms:.2f}/day\n")
    return mr, ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=".")
    p.add_argument("--plant", type=int, default=2, choices=(1, 2))
    p.add_argument("--model", default="solar_battery_model.keras")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_known_args()[0]

    df = load_plant(args.data_dir, args.plant)
    probe = SolarBatteryEnv(df, eval_mode=True, seed=args.seed)
    n = len(probe.eval_days)
    print(f"Plant {args.plant}: {n} held-out eval days (never trained on): "
          f"{[str(d) for d in probe.eval_days]}\n")

    rng = random.Random(args.seed)
    results = {}
    results["random"] = run_policy(
        df, "random", lambda s: rng.randint(0, len(ACTIONS) - 1), n, args.seed)
    results["heuristic"] = run_policy(
        df, "heuristic", heuristic_action, n, args.seed)

    if os.path.exists(args.model):
        import tensorflow as tf
        model = tf.keras.models.load_model(args.model, compile=False)

        def greedy(s):
            q = model(s.reshape(1, -1), training=False).numpy()
            return int(np.argmax(q[0]))

        results["trained"] = run_policy(df, "trained", greedy, n, args.seed)
    else:
        print(f"!! Model file not found: {args.model}")
        print("   Pass --model /full/path/to/solar_battery_model.keras")

    print("----- Held-Out Evaluation (generalization test) -----")
    for k, (mr, ms) in results.items():
        print(f"{k:9s}: mean reward {mr:6.2f} | mean $ saved/day {ms:5.2f}")
    print("------------------------------------------------------")


if __name__ == "__main__":
    main()