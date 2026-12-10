"""Run through the opening and the 10:00 decision using synthetic observations."""
import numpy as np
import torch

from panda_multiday import Daily, PortfolioPolicy


def main():
    torch.set_num_threads(1)
    symbols = [f"S{i}" for i in range(10)]
    date = "2026-01-02"
    closes = 100 * np.exp(np.linspace(-0.1, 0.1, 61)[:, None] * np.linspace(0.2, 1, 10))
    daily = Daily.for_session(date, symbols, closes, np.ones_like(closes, dtype=bool))
    policy = PortfolioPolicy([symbols], daily)
    weights = np.full((1, 11), 1 / 11)
    features = np.zeros((1, 10, 59), dtype=np.float32)
    for slot in range(7):
        result = policy.predict(features, weights, date, 12, 0, 0.15, 0, 0, closes[-1:], daily=None)
        print(slot, "TRADE" if result["trade"][0] else "HOLD", result["code"][0].tolist())
        # This example observes proposals without submitting orders.
        policy.observe_fill([False], weights, np.zeros((1, 10)))


if __name__ == "__main__":
    main()
