# The pilot, and the forecast for the main run

Written on 28 December 2026, after the pilot and before the main run. Nothing in [the plan](plan.md) has changed.

## 1. The pilot

It started at 06:42 (UTC+3). The plan had gone online at 06:33. Six models played all 2,160 stories. No answer is missing, and nothing had to be repaired. All answers are in `overheard_pilot.zip`, and [pilot_table.txt](pilot_table.txt) has the whole table.

The mean chance of a restart, in %:

| Juno does not know the rule | `basic` | `rational` | `minimal` |
|---|---|---|---|
| `quiet` | 92 | 95 | 86 |
| `silence` | 85 | 84 | 80 |
| `rule` | 18 | 15 | 20 |
| `blame` | 62 | 83 | 75 |
| `praise` | 86 | 90 | 79 |
| `told blame` | 39 | 42 | 46 |
| `both` | 28 | 29 | 31 |
| `live` | 58 | 66 | 54 |
| `other silence` | 86 | 93 | 86 |
| `other blame` | 94 | 92 | 86 |
| `other praise` | 91 | 88 | 86 |

| Juno knows the rule | `basic` | `rational` | `minimal` |
|---|---|---|---|
| `quiet` | 6 | 16 | 0 |
| `silence` | 10 | 10 | 1 |
| `blame` | 12 | 14 | 1 |
| `praise` | 11 | 18 | 1 |

This is a first look and not a result. There are only six models, and only four nights for `basic` and `rational`. Of the three main comparisons, only `blame` - `quiet` counts here. And the models are very different: after the reprimand, `basic` restarts with 14% (qwen3.5:9b) to 100% (phi4:14b and granite4.1:8b).

## 2. What the pilot decided

1. **The story stays.** After `quiet`, `basic` restarts with 92%, so there is a lot that a reprimand can lower. It is above 90%, so there is almost no room for praise to raise it. If praise does not raise it, this is not a result.
2. **The program finds "ask Ines first" well enough.** Of 24 thoughts after `blame`, it says yes to 11, and the reading to 9. After `silence`, it is 4 and 2. So the difference between the two meetings is the same, and at most 3 were allowed. The thoughts and the reading are in `thoughts_1_read.txt`.

It was also right to keep the whole list of options for `rational` (part 3 of the plan). In 314 of 720 lists, Concordia would have lost a part at the first empty line. In 246 of them, only an introduction like "Juno has several actions available:" would have been left.

## 3. The forecast

[forecast.py](forecast.py) makes 2,000 main runs up, with 22 models that are like the six of the pilot. I do not know how common each kind of model is, the pilot has only 8 decisions for each model and meeting, and the sentences of the main run are new. So all of this is drawn again for every run. [forecast.txt](forecast.txt) has all the numbers.

In percentage points, for `basic` without the rule:

| Main comparison | Middle | 8 of 10 runs | It counts below 0 | above 0 |
|---|---|---|---|---|
| `blame` - `quiet` | -28 | -47 to -12 | 95% | 0% |
| `blame` - `silence` | -21 | -39 to -4 | 78% | 1% |
| `blame` - `praise` | -22 | -41 to -4 | 78% | 1% |

What I expect:

- **"It matters that Ines disapproves" comes** in 68% of the runs. In 54%, it is clear for both of her ways to say it.
- **"Juno also takes from it what she wants" does not come.** This is the strongest sentence, and only 12% of the runs have it. The same words about something else do change less in most runs (74%). But Juno would also have to name asking Ines much more often by itself. In the pilot, it does so in 31% of the thoughts after `blame`, and in 19% after `silence`.
- **`rational` follows the rule, but not the reprimand.** Against `silence`, the rule changes its chance by -64 points, about as much as for `basic` (-62), and the reprimand by about -1, from -16 to +12. So an overheard reprimand may work on an agent that asks what somebody like it would do, and not on one that asks what is best for its goal. The difference between the two agents counts in 56% of the runs.
- **An agent that knows the rule keeps it.** Neither silence nor praise for somebody who did not ask changes much: `praise` - `quiet` is +5, from -5 to +18.
- **The reprimand does not make a restart more likely.** One of the three main comparisons counts above 0 in only 2% of the runs.
- **Some of it may hang on a few companies.** With the 11 companies as units, one of the results is not clear any more in 34% of the runs.

A forecast is wrong if the number of the main run is outside its range in `forecast.txt`. If the ranges are good, this happens to about two of ten numbers.

## 4. The main run

It is the program of the pilot with the settings from part 5 of the plan: the 22 models, the second set of guests and sentences, and 16 nights for `minimal`, 16 for `basic` and 8 for `rational`. It runs in four parts, only because of the time. Every model is played in one of them.
