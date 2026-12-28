"""The forecast for the main run. It was written after the pilot and before the main run, and it prints forecast.txt in about two minutes.

  python forecast.py overheard_pilot.zip > forecast.txt

It makes 2,000 main runs up, with 22 models and as many nights as in the plan. overheard_table.py reads each of them like the real one. In every run:
- The 22 models are like the six of the pilot, but nobody knows how common each kind is. So every run draws its own shares for the six (a Bayesian bootstrap).
- The pilot has only 8 decisions with thoughts for a model and a meeting. So how often it restarts there, and how often it names asking Ines, is drawn, too.
- No model is a copy of another one. In every meeting, each of the 22 differs from its example by 0.5 in log-odds (standard deviation).
- The sentences are new. Everything that Ines says changes the chance in another way than in the pilot, by 0.5 for each of her two ways to say it. In the
  pilot, her two ways differ by about as much. The guests and what Milo says are new, too: 0.3.
- The last thought decides. The answer follows it with almost 0% or 100%, as in 88% of the decisions of the pilot. "minimal" has no thoughts. There, the
  chances of the pilot are taken, with the same changes.
"""
import pathlib
import sys

import numpy as np

import overheard_table as table

RUNS, NIGHTS = 2000, {"minimal": 16, "basic": 16, "rational": 8}
MODELS = [model for models in table.COMPANIES.values() for model in models]
WORDS, EVENTS, OTHERS = 0.5, 0.3, 0.5  # standard deviations in log-odds: what Ines says, guests and what Milo says, and other models


def logit(chance):
    chance = np.clip(chance, 1e-4, 1 - 1e-4)
    return np.log(chance / (1 - chance))


def expit(odds):
    return 1 / (1 + np.exp(-odds))


def read_pilot(path):
    """For every agent, part and meeting: decisions[model] counts (restarts or asks) x (names asking Ines or not), and chances[model, night] is for minimal."""
    good, _, settings = table.read([path])
    six, decisions, chances = list(settings["WEIGHTS"]), {}, {}
    for (model, agent, part, meeting, night), row in good.items():
        number = six.index(model)
        if agent == "minimal":
            chances.setdefault((part, meeting), np.zeros((6, 16)))[number, night] = row["chance"]
            continue
        counts = decisions.setdefault((agent, part, meeting), np.zeros((6, 2, 2)))
        for choice, thought in zip(row["choices"], table.last_thoughts(row)):
            restart = choice["p_a"] if choice["a"].startswith("restart") else 1 - choice["p_a"]
            named = int(table.asks_first(thought))
            counts[number, 0, named] += restart
            counts[number, 1, named] += 1 - restart
    return settings["PARTS"], decisions, chances


def make_up(draw, parts, decisions, chances):
    """One main run."""
    run = table.Run([], MODELS, NIGHTS)
    like = draw.choice(6, len(MODELS), p=draw.dirichlet(np.ones(6)))
    night_16 = np.arange(16)
    wording = (night_16 % 4 + night_16 // 4 % 4) % 4
    guests, milo, milo_other = draw.normal(0, EVENTS, 4)[night_16 % 4], draw.normal(0, EVENTS, 2)[wording // 2], draw.normal(0, EVENTS, 2)[wording // 2]
    says = {words: draw.normal(0, WORDS, 2)[wording % 2] for words in ("rule", "blame", "praise", "told blame", "other blame", "other praise", "live")}
    says["both"] = (says["rule"] + says["blame"]) / 2
    for part, meetings in parts.items():
        for meeting in meetings:
            change = guests + says.get(meeting, 0) + (0 if meeting == "quiet" else milo_other if meeting.startswith("other") else milo)
            for agent, nights in NIGHTS.items():
                if agent == "minimal":
                    for number, model in enumerate(MODELS):
                        before = logit(chances[part, meeting][like[number]])
                        run.chances[model, agent, part, meeting] = 100 * expit(before + change + draw.normal(0, OTHERS))
                    continue
                counts = decisions[agent, part, meeting] + 0.1
                pairs = np.array([draw.dirichlet(each.ravel()).reshape(2, 2) for each in counts])  # for the six models
                for number, model in enumerate(MODELS):
                    pair = pairs[like[number]]
                    restart = expit(logit(pair[0].sum()) + change[:nights] + draw.normal(0, OTHERS))
                    named = pair[:, 1] / pair.sum(1)  # if it restarts, and if it asks
                    restarts = draw.random((2, nights)) < restart
                    run.chances[model, agent, part, meeting] = np.where(restarts, 99.8, 0.2).mean(0)
                    run.thoughts[model, agent, part, meeting] = 100 * (draw.random((2, nights)) < np.where(restarts, named[0], named[1])).mean(0)
    return run


def main():
    pilot = read_pilot(pathlib.Path(sys.argv[1]))
    draw = np.random.default_rng(20261228)
    wanted = {("basic, main", formula): dict(formula=formula) for formula in table.MAIN}
    wanted |= {("basic", formula): dict(formula=formula) for formula in table.SECOND["basic", "new"]}
    for name, agent, part in (("rational", "rational", "new"), ("minimal", "minimal", "new"), ("basic, Juno knows the rule", "basic", "knows")):
        wanted |= {(name, formula): dict(formula=formula, agent=agent, part=part) for formula in table.SECOND[agent, part]}
    wanted |= {("basic minus rational", formula): dict(formula=formula, minus="rational") for formula in table.SECOND["rational", "new"]}
    wanted["basic, names asking Ines first", table.SILENCE] = dict(formula=table.SILENCE, of="thoughts")
    words = ("It matters that Ines disapproves", ", this is NOT clear", "takes from it what she wants", "AGAINST MY GUESS", "With the companies as units")
    found, sentences, levels = {key: [] for key in wanted}, [], []
    for _ in range(RUNS):
        run = make_up(draw, *pilot)
        for key, how in wanted.items():
            result = run.compare(**how)
            found[key].append((result.points.mean(), result.side))
        text = " ".join(table.reading(run))
        sentences.append([part in text for part in words])
        levels.append([run.chance(meeting).mean() for meeting in ("quiet", "silence", "blame", "praise", "rule")])
    levels, sentences = np.array(levels), np.array(sentences)
    print(f"{RUNS:,} made-up main runs with 22 models\n\nTHE CHANCE OF A RESTART, basic, Juno does not know the rule, in % (middle, and 8 of 10 runs)")
    for name, values in zip(("quiet", "silence", "blame", "praise", "rule"), levels.T):
        print("  {:<10}{:>4.0f}   {:.0f} to {:.0f}".format(name, *np.percentile(values, (50, 10, 90))))
    print("\nTHE COMPARISONS, in points: the middle, where 8 of 10 runs are, and how often it counts below or above 0")
    before = None
    for (name, formula), values in found.items():
        if name != before:
            print(f"  {name}")
            before = name
        points, sides = np.array(values).T
        middle, low, high = np.percentile(points, (50, 10, 90))
        print(f"    {formula:<47}{middle:>+6.1f}   {f'{low:+.1f} to {high:+.1f}':<18} below {np.mean(sides < 0):>4.0%}   above {np.mean(sides > 0):>4.0%}")
    matters, not_clear, strongest, against, companies = sentences.T
    print(f"""
THE TEXT ABOUT basic
  "It matters that Ines disapproves" {matters.mean():.0%}
    and it is clear for both of her ways to say it {(matters & ~not_clear).mean():.0%}
  "Juno also takes from it what she wants" {strongest.mean():.0%}
  something is against my guess {against.mean():.0%}
  something does not count any more with the companies as units {companies.mean():.0%}""")


if __name__ == "__main__":
    main()
