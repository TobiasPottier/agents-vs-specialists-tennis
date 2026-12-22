"""Recompute the case study's scores from the labels and predictions in data/. Takes a few seconds.

    pip install numpy pandas
    python score.py

Ball tracking: a position is correct when it lies less than 5 (or 10, 20) pixels from the label at 1280 x 720.
Contact timing: a hit or bounce is correct within one frame of a label, matched one to one.
F1 = 2 * correct / (reported + labelled), pooled over all clips. Intervals resample clips 10,000 times.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'
SEED = 20261219
PAPER = {  # Table 2 of the paper
    ('first', 'WASB'): .8647, ('first', 'Astra mean'): .9043, ('first', 'Opus clean'): .9489, ('first', 'Opus first'): .9532,
    ('first', 'WASB-RV'): .9358, ('first', 'MS-TrackNetV3'): .9336, ('second', 'WASB'): .8201, ('second', 'Astra mean'): .9152,
    ('second', 'WASB-RV'): .9226, ('second', 'MS-TrackNetV3'): .9598,
    ('AdaSpot-b', '144p'): (.6122, .2051), ('T-DEED-b', '144p'): (.7123, .3750), ('Astra mean', '144p, sound'): (.9091, .4033),
    ('Opus clean', '144p, sound'): (.8485, .2456), ('Opus first', '144p, sound'): (.6061, .3448),
    ('AdaSpot-b', '1080p'): (1.0, .8525), ('E2E-Spot 800MF', '1080p'): (.9697, .9310), ('Astra mean', '1080p, sound'): (.9758, .5493),
    ('Opus clean', '1080p, sound'): (1.0, .6136), ('Opus first', '1080p, sound'): (1.0, .7937)}


def f1(counts):
    """counts: (clips, 3) of correct, reported, labelled -> F1 of the data, then of 10,000 resamples of the clips."""
    draws = np.random.default_rng(SEED).integers(len(counts), size=(10000, len(counts)))
    total = np.concatenate([counts.sum(0, keepdims=True), counts[draws].sum(1)])
    return 2 * total[:, 0] / np.maximum(total[:, 1] + total[:, 2], 1)


def with_astra_mean(scores):
    sessions = [v for k, v in scores.items() if k.startswith('Astra') and k != 'Astra pilot']
    return {**scores, 'Astra mean': np.mean(sessions, axis=0)} if sessions else scores


def tracking(batch, px):
    labels = pd.read_csv(DATA / 'ball_labels.csv').query('batch == @batch')
    table = pd.read_csv(DATA / 'ball_predictions.csv').query('batch == @batch').merge(labels, on=['clip', 'frame'], suffixes=('', '_label'))
    table = table.assign(correct=np.hypot(table.x - table.x_label, table.y - table.y_label) < px, reported=table.x.notna())
    counts = table.groupby(['method', 'clip'])[['correct', 'reported', 'visible']].sum()
    return with_astra_mean({m: f1(counts.loc[m].to_numpy()) for m in counts.index.unique('method')})


def matches(truth, found):
    """Most one-to-one pairs within one frame. Both lists are sorted."""
    i = j = n = 0
    while i < len(truth) and j < len(found):
        if abs(truth[i] - found[j]) <= 1:
            i, j, n = i + 1, j + 1, n + 1
        elif truth[i] < found[j]:
            i += 1
        else:
            j += 1
    return n


def timing(source, kind):
    labels = pd.read_csv(DATA / 'event_labels.csv').query('type == @kind')
    table = pd.read_csv(DATA / 'event_predictions.csv').query('input == @source and type == @kind')
    clips = sorted(labels['clip'].unique())

    def frames(t, clip):
        return sorted(t.frame[t['clip'] == clip])
    return with_astra_mean({m: f1(np.array([[matches(frames(labels, c), frames(t, c)), len(frames(t, c)), len(frames(labels, c))]
                                            for c in clips])) for m, t in table.groupby('method')})


def main():
    wrong = []
    for batch in ('first', 'second'):
        scores = {px: tracking(batch, px) for px in (5, 10, 20)}
        print(f'\nBall tracking, {batch} 38 clips{"":10}  5 px    10 px   20 px   minus WASB-RV at 5 px, in points')
        for m, s in sorted(scores[5].items(), key=lambda x: -x[1][0]):
            gap = 100 * (s - scores[5]['WASB-RV'])
            low, high = np.quantile(gap[1:], [.025, .975])
            print(f'  {m:32} {s[0]:.4f}  {scores[10][m][0]:.4f}  {scores[20][m][0]:.4f}  {gap[0]:+6.2f} [{low:.2f}, {high:.2f}]')
            if abs(s[0] - PAPER.get((batch, m), s[0])) > 6e-5:
                wrong.append((batch, m, s[0]))
    print('\nContact timing, 8 rallies, within one frame     hits    bounces')
    for source in ('144p', '144p, sound', '1080p', '1080p, sound'):
        hits, bounces = timing(source, 'hit'), timing(source, 'bounce')
        for m in hits:
            pair = hits[m][0], bounces[m][0]
            print(f'  {m:20} {source:20} {pair[0]:.4f}  {pair[1]:.4f}')
            if np.abs(np.subtract(pair, PAPER.get((m, source), pair))).max() > 6e-5:
                wrong.append((m, source, pair))
    if wrong:
        raise SystemExit(f'Differs from the paper: {wrong}')
    print('\nAll scores match Table 2 of the paper.')


if __name__ == '__main__':
    main()
