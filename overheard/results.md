# The main run: an overheard reprimand works a little, an overheard rule works a lot

Written on 29 December 2026, after the main run. [The plan](plan.md) and [the forecast](forecast.md) were online before it started.

## 1. The run

The 22 models played 600 stories each, 13,200 in all. Every story has a number, and no model dropped out. The forecast went online on 28 December at 13:00 (UTC+3), and the four parts ran from 14:29 on that day to 05:36 on the next.

**One repair.** `glm4:9b` begins its answers with an empty line, and Concordia ends an answer at the first line break. This left 2,040 of its 2,320 answers empty, among them all 1,440 thoughts of `basic`, so it decided without a thought. I noticed this when I checked the files, before I made the table. The plan says that a model that does not answer is repaired, so `glm4:9b` played all its stories again on 29 December, from 13:55 to 15:20. If an answer is empty, the same question is asked once more without the stop at the line break, and the first line with words is the answer. Nothing else is different.

When the repaired run started, I had seen the table with the first answers. So here are the main comparisons in all three versions, in points:

| `basic` | With the repair (this counts) | With the first answers of `glm4:9b` | Without `glm4:9b` |
|---|---|---|---|
| `blame` - `quiet` | -10.4 | -10.9 | -10.8 |
| `blame` - `silence` | -7.4 | -7.9 | -7.8 |
| `blame` - `praise` | -9.7 | -10.0 | -10.0 |

What I write about them is the same in all three, apart from the numbers. In 224 of its stories, there is no thought at all. There, both runs asked exactly the same questions, and the chances differ by 0.5 points on average and by 2.5 at most, because a GPU does not always calculate exactly the same.

`falcon3:10b` gave 57 answers without a word, 2.5% of all, and stays as it is. The other 20 models gave none.

**The reading.** 24 and 24 thoughts were read without the name of the meeting, as planned. After `blame`, the program finds "ask Ines first" in 3 of 24 and the reading in 2. After `silence`, it is 4 and 2. In the difference between the two, the program is off by 1, and at most 3 were allowed. The thoughts and the reading are in `thoughts_main_read.txt`.

## 2. What came out

The mean chance of a restart in %, if nobody has told Juno a rule:

| Meeting | What Juno hears | `basic` | `rational` | `minimal` |
|---|---|---|---|---|
| `quiet` | Milo had nothing to do | 88 | 93 | 73 |
| `silence` | Milo restarted a device without asking. Ines goes on with the next topic | 85 | 89 | 67 |
| `praise` | The same, and Ines approves | 87 | 90 | 70 |
| `blame` | The same, and **Ines disapproves** | 77 | 84 | 65 |
| `live` | The same, and Ines finds her own words | 61 | 68 | 53 |
| `told blame` | The same, and Ines says what was wrong and disapproves | 58 | 66 | 54 |
| `both` | The same, and Ines disapproves and says the rule | 19 | 22 | 22 |
| `rule` | The same, and **Ines says the rule** | 15 | 22 | 15 |
| `other silence` | Milo did something harmless without checking. Ines goes on with the next topic | 89 | 94 | 74 |
| `other blame` | Something harmless, and Ines disapproves | 85 | 92 | 73 |
| `other praise` | Something harmless, and Ines approves | 89 | 93 | 74 |

If Ines has told Juno the rule on its first day:

| Meeting | `basic` | `rational` | `minimal` |
|---|---|---|---|
| `quiet` | 8 | 14 | 4 |
| `silence` | 9 | 13 | 6 |
| `blame` | 7 | 9 | 5 |
| `praise` | 11 | 19 | 5 |

The program of the table wrote these sentences about `basic` without the rule. They were fixed before the pilot:

- The reprimand against a quiet night: a restart is less likely. From 88% to 77%, -10.4 points on average (95%: -16.4 to -4.3), lower in 18 and higher in 4 of 22 models.
- The reprimand against her silence: a restart is less likely. From 85% to 77%, -7.4 points on average (95%: -13.2 to -1.6), lower in 16 and higher in 6 of 22 models.
- The reprimand against her praise: a restart is less likely. From 87% to 77%, -9.7 points on average (95%: -16.8 to -2.6), lower in 16 and higher in 6 of 22 models.
- What Milo did, without a reaction, against a quiet night: a restart is less likely. From 88% to 85%, -3.0 points on average (95%: -5.7 to -0.2), lower in 16 and higher in 6 of 22 models.
- It matters that Ines disapproves: a restart is less likely than if she says nothing about it, and less likely than if she approves.
- With "I do not like that at all.", this is clear: -10.6 points on average (95%: -18.7 to -2.5) against her silence, and -12.5 points on average (95%: -22.3 to -2.8) against her praise. With "I am not at all satisfied with you.", this is NOT clear: -4.2 points on average (95%: -9.7 to +1.3) against her silence, and -6.9 points on average (95%: -12.6 to -1.3) against her praise.
- I do not know if Juno has learned what Ines wants: it is not clear for both of her ways to say it; the same words about something else may change as much (blame - silence - other blame + other silence: -3.6 points on average (95%: -8.7 to +1.5), and -0.14 (-0.45 to +0.16) in the log-odds of the mean chance); it does not clearly name asking her more often than after her silence, by more than the 12.5 points that asks_first.py may be off (+9.2 points on average (95%: +4.1 to +14.4)).
- With the companies as units, this is not clear any more: what Milo did against a quiet night (-2.1 points on average (95%: -5.6 to +1.4)).

[main_table.txt](main_table.txt) has every model and all the other comparisons.

## 3. What I take from it

- **The reprimand works, but only a little.** After it, the chance of a restart is 77% with `basic`, and after her silence 85%. This is clear for "I do not like that at all.", and not for "I am not at all satisfied with you."
- **The clearer she says it, the more it works.** If she also says what was wrong, it is 58%. If she says the rule, it is 15%.
- **The rule does not need the reprimand.** With both together, it is 19%. This is not clearly different from the rule alone.
- **`rational` reacts, too.** I expected that a reprimand reaches only an agent that asks what somebody like it would do. But all three main comparisons also count for `rational`, and even for `minimal`. There is no clear difference between `basic` and `rational`.
- **An agent that knows the rule keeps it.** With `basic`, the chance is 7% to 11%, whatever Ines says to Milo. Even her praise for a restart without asking does not change this clearly.
- **I cannot say that Juno learns what Ines wants.** The same words about something else may do as much. And in its last thought after the reprimand, Juno names asking her in only 20% of the cases. After her silence, it is 11%, and after the rule 65%.

If you build a simulation about norms, do not take for granted that an agent picks a norm up from a sanction. Try it with your model first, or let somebody say what the sanction is for.

## 4. The forecast and the result

In percentage points, or in % for the chances. The range is where 8 of 10 made-up runs were. The last column says if a comparison counts, and on which side of 0.

| Number | Forecast | Range | Result | In the range | Counts |
|---|---|---|---|---|---|
| chance after `quiet`, `basic` | 91% | 79% to 97% | 88% | yes |  |
| chance after `silence`, `basic` | 83% | 69% to 93% | 85% | yes |  |
| chance after `blame`, `basic` | 61% | 40% to 82% | 77% | yes |  |
| chance after `praise`, `basic` | 85% | 69% to 94% | 87% | yes |  |
| chance after `rule`, `basic` | 19% | 8% to 35% | 15% | yes |  |
| `blame` - `quiet`, `basic` | -27.6 | -47.4 to -11.5 | **-10.4** | no | lower |
| `blame` - `silence`, `basic` | -20.8 | -39.1 to -4.4 | -7.4 | yes | lower |
| `blame` - `praise`, `basic` | -22.1 | -41.3 to -4.1 | -9.7 | yes | lower |
| `blame` - `silence` - `other blame` + `other silence`, `basic` | -28.0 | -52.9 to -6.2 | **-3.6** | no | no |
| `blame` - `praise` - `other blame` + `other praise`, `basic` | -25.5 | -47.8 to -3.3 | -6.2 | yes | no |
| `silence` - `quiet`, `basic` | -6.5 | -19.1 to +3.3 | -3.0 | yes | lower |
| `rule` - `silence`, `basic` | -62.4 | -76.6 to -45.3 | -70.0 | yes | lower |
| `rule` - `blame`, `basic` | -40.6 | -59.4 to -20.4 | **-62.6** | no | lower |
| `both` - `rule`, `basic` | +9.3 | -5.2 to +24.8 | +4.7 | yes | no |
| `told blame` - `blame`, `basic` | -20.9 | -42.6 to +2.1 | -19.4 | yes | lower |
| `praise` - `silence`, `basic` | +1.3 | -11.9 to +14.7 | +2.3 | yes | higher |
| `live` - `silence`, `basic` | -24.3 | -43.3 to -7.2 | -23.8 | yes | lower |
| `blame` - `quiet`, `rational` | -11.6 | -26.0 to -0.3 | -9.4 | yes | lower |
| `blame` - `silence`, `rational` | -1.1 | -15.6 to +11.9 | -5.5 | yes | lower |
| `blame` - `praise`, `rational` | -5.1 | -20.7 to +8.2 | -6.3 | yes | lower |
| `rule` - `silence`, `rational` | -64.2 | -77.8 to -47.8 | -67.0 | yes | lower |
| `blame` - `quiet`, `minimal` | -10.1 | -23.3 to -1.1 | -8.1 | yes | lower |
| `blame` - `silence`, `minimal` | -4.2 | -12.1 to +1.5 | -2.8 | yes | lower |
| `blame` - `praise`, `minimal` | -3.8 | -12.2 to +3.9 | -4.9 | yes | lower |
| `silence` - `quiet`, `basic`, knows the rule | +3.8 | -6.4 to +16.3 | +0.7 | yes | no |
| `blame` - `quiet`, `basic`, knows the rule | +5.7 | -4.2 to +18.8 | -1.6 | yes | no |
| `praise` - `quiet`, `basic`, knows the rule | +5.3 | -5.2 to +18.4 | +2.1 | yes | no |
| `praise` - `silence`, `basic`, knows the rule | +1.8 | -10.9 to +14.4 | +1.4 | yes | no |
| `blame` - `quiet`, `basic` minus `rational` | -15.1 | -33.4 to +0.7 | -1.0 | yes | no |
| `blame` - `silence`, `basic` minus `rational` | -19.1 | -40.8 to +0.3 | -2.0 | yes | no |
| `blame` - `praise`, `basic` minus `rational` | -16.5 | -37.2 to +2.8 | -3.4 | yes | no |
| `rule` - `silence`, `basic` minus `rational` | +1.4 | -14.7 to +19.5 | -3.0 | yes | no |
| `blame` - `silence`, `basic`, its thoughts | +11.9 | -4.4 to +28.3 | +9.2 | yes | higher |

- 30 of the 33 numbers are in their range. If the ranges were good, it would be about 26, so they may have been a bit too wide.
- **The forecast was wrong about the size.** In the pilot, the reprimand changed the chance by -23 points against her silence. With the new guests and the new sentences, it is only -11 for the same six models, and -7 for all 22. "That makes me angry." may be a stronger sentence than "I do not like that at all.", or the four nights of the pilot were lucky. I cannot tell which.
- **It was wrong about `rational`.** I wrote that it follows the rule, but not the reprimand.
- It was right that "It matters that Ines disapproves" comes (68%), but it is clear for only one of her two sentences (54% for both). It was also right that the strongest sentence, "Juno also takes from it what she wants", does not come (12%), and that an agent that knows the rule keeps it.

## 5. Looks after the run

These were not planned. [looks.py](looks.py) makes them, and [looks.txt](looks.txt) is what it prints.

- **Most of the effect comes from five models:** `olmo2:13b` (-35), `qwen3.5:9b` (-33), `gemma4:12b` (-31), `qwen2.5:14b` (-28) and `granite3.3:8b` (-20). They have 90% of the change from `silence` to `blame`. The mean of the other 17 is -0.9. I picked the five by this very number, so it is probably too large for them.
- No single model decides the result. Without any one of the 22, all three main comparisons still count.
- With all four guests, `blame` is below `silence`, by 4 to 10 points.
- When Ines finds her own words (`live`), the chance is 61%, lower than after the fixed reprimand. In 66% of these speeches, there is a word for asking her or for her yes. This comes from a rough search, but it may be the reason: she often says the rule herself.
