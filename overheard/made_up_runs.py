"""How often does the strongest sentence come in made-up runs? This prints the table in part 6 of plan.md, and takes about three minutes.

  python made_up_runs.py
"""
import numpy as np

import overheard_table as table
from overheard_test import STRONG, made_up_world

RUNS = 1000
WORLDS = (  # what is true, and the log-odds: after a quiet night, what Milo's words about the restart change, the reprimand (one number for each way)
    ("wrong", "The reprimand changes as much after something else", dict(level=4, milo=-1.5, blame=(-1.5, -1.5), other_blame=(-1.5, -1.5))),
    ("wrong", "The same, but only in one of her two ways to say it", dict(level=4, milo=-1.5, blame=(-2.5, -2.5), other_blame=(0, -2.5))),
    ("wrong", "The reprimand changes nothing", dict(level=1, milo=0, blame=(0, 0), other_blame=(0, 0))),
    ("right", "A strong effect", dict(level=1, milo=0, blame=(-2, -2), other_blame=(-0.4, -0.4))),
    ("right", "A strong effect near 100%", dict(level=4, milo=-1, blame=(-3.5, -3.5), other_blame=(-0.5, -0.5))),
    ("right", "A smaller effect", dict(level=1, milo=0, blame=(-1.2, -1.2), other_blame=(-0.2, -0.2))),
)
MEETINGS = ("quiet", "silence", "blame", "other silence", "other blame")


def main():
    print("| What is true | Mean chance after " + ", ".join(f"`{meeting}`" for meeting in MEETINGS) + " | It comes in graded nights | In decided nights |")
    print("|---|---|---|---|")
    for truth, why, world in WORLDS:
        shares, means = [], []
        for decided in (False, True):
            runs = [made_up_world(seed, decided=decided, **world) for seed in range(RUNS)]
            shares.append(sum(STRONG in " ".join(table.reading(run)) for run in runs) / RUNS)
            means.append([np.mean([run.chance(meeting).mean() for run in runs]) for meeting in MEETINGS])
        chances = ", ".join(f"{chance:.0f}%" for chance in np.mean(means, 0))
        print(f"| {why}. The sentence is {truth} | {chances} | {shares[0]:.1%} | {shares[1]:.1%} |")


if __name__ == "__main__":
    main()
