# When does a general-purpose agent beat a purpose-built system?

A case study in tennis video. Two general AI agents, GPT-6.3 Astra and Claude Opus 5.6, followed the ball and timed hits
and bounces in broadcast clips, without labels. We compared them with vision models trained for the job.

**[Read the paper (PDF)](case_study.pdf)**

It follows up on [Sang et al.](https://arxiv.org/abs/2612.33016), who compared general and purpose-built agents on 20
benchmarks but left out trained vision models. This is an independent study and has not been peer reviewed.

## Results

Ball tracking on 38 clips from 38 matches (F1, within 5 pixels):

| Method | F1 |
| --- | --- |
| Specialist (WASB), released weights | 0.865 |
| GPT-6.3 Astra, mean of five sessions | 0.904 |
| The same specialist, fine-tuned on similar footage | 0.936 |
| Claude Opus 5.6, one clean session | 0.949 |

Timing in eight full HD rallies (F1, within one frame):

| Method | Hits | Bounces |
| --- | --- | --- |
| Best released specialist for each | 1.000 | 0.931 |
| GPT-6.3 Astra, mean of five sessions | 0.976 | 0.549 |
| Claude Opus 5.6, one clean session | 1.000 | 0.614 |

- **Most of Astra's lead came from the specialist being on unfamiliar footage.** Fine-tuned, the same network took the
  lead on the first 38 clips and showed no clear difference on 38 others.
- **Opus trained a small detector on its own tracks.** That only drew level with the fine-tuned specialist. Its own
  corrections by eye put it ahead.
- **Both agents counted bounces before and after the rally,** which the labels leave out. That explains much of the bounce gap.

## Limits

One sport, two tasks and few sessions. The Opus lead is small and rests on one clean session. An earlier Opus session
scored 0.953 but was not blind to the study's aim. An Astra pilot with a different request scored 0.942 and is not in the
mean. Claude helped run the experiments, score them and write the paper, so it is not an independent judge of its own result.

## Check the scores

```sh
pip install -r requirements.txt
python score.py
```

This recomputes the scores from every method's predictions, with intervals, and compares them with the paper's main table.

## What is here

| Path | Contents |
| --- | --- |
| `case_study.pdf` | The paper |
| `score.py` | Scoring, on its own |
| `data/` | Labels, and what each method predicted for them |
| `prompts/` | The exact task prompts |
| `opus_clean_run/` | The output, reports and code of the clean Opus sessions, as they left them |

Ball positions in `data/` are in pixels at 1280 x 720. Only labelled frames are listed, and an empty position means the
method reported no ball. Frames count from zero. "WASB-RV" is the fine-tuned specialist. "No edits" and "no network" are replays of the
clean Opus session's own code without those parts.

The broadcast footage is not included, because its rights belong to the broadcasters.

## Licence

Our code and predictions are under the [MIT licence](LICENSE). The paper is © 2026 Tobias Pottier.
The labels come from [RacketVision](https://github.com/OrcustD/RacketVision) (MIT) and
[E2E-Spot](https://github.com/jhong93/spot) (BSD 3-Clause). Their notices are in [data/NOTICE.txt](data/NOTICE.txt).
