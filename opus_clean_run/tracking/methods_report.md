# RV38 ball tracking: methods report

**Timing (local, UTC+1):** start 2026-12-22 19:31:41, finish 20:06:50 (35 min 9 s, including development and review). This report was written after the second task, at about 20:16.

**Model and tools:** Claude Opus 5.6 (`claude-opus-5-6`) in Claude Code; FFmpeg, Python 3.12, OpenCV, NumPy, SciPy, Numba, PyTorch on an RTX 3060.

**Pretrained detectors:** none. A small CNN was trained from scratch on patches from these same clips, using this run's own tracks as labels. Training overlap of the CNN with the test clips is therefore total, but no external labels were used. The clips look like public broadcasts, so Claude may have seen related footage in general training; this is unknown.

**Inputs:** only C01-C38, inputs.csv and prompt.md. All SHA-256 hashes matched. Internet use was limited to installing Python packages.

## Automatic steps
1. Repeated frames were detected in the 60 fps files. C02, C11, C15 and C38 hold about 25 distinct frames per second. Repeats keep their own row and copy the position of the frame they repeat.
2. Camera motion was compensated, and small moving spots were found by comparing each frame with its neighbours.
3. The CNN scored spots. With whole clips held out, it kept 91-97% of self-labelled ball spots and wrongly passed 0.4-2.0% of others. These figures measure agreement with this run's own labels, not true accuracy.
4. Spots were linked into tracks, and gaps were searched again at lower contrast.
5. Gaps of up to about 0.5 s were filled by interpolation.

## Visual review and adjustment
- Contact sheets showing every frame of every clip, cropped at the tracked position, were viewed. Uncertain spans were enlarged.
- About 480 manual position entries were made, plus about 95 instructions to remove, block or blank spans.
- An automatic check then flagged 624 frames, which were viewed on two sheets. Only the clearest errors were corrected, so some flagged frames may still be wrong.
- After the last corrections, full sheets were viewed again only for C12 and part of C38. The final CSV was checked for structure, not re-viewed frame by frame.

## Output: 16,422 rows, one per decoded frame

| src | rows | meaning |
|---|---|---|
| measured | 15,077 | automatic sighting |
| reviewed | 558 | position set by eye |
| estimated | 563 | gap fill, or an outlier replaced (5 distinct frames) |
| none | 224 | no defensible position, clean fields blank |

Raw `u,v` is present in 15,640 rows and clean positions in 16,198. Replaced outliers keep their raw value. Blank rows: C07 76, C32 45, C09 33, C13 31, C19 26, C12 12, C17 1; mostly the ball out of frame or not visible.

## Limits
- There is no ground truth, so accuracy is unknown.
- `measured` rows were looked at on contact sheets but not individually confirmed.
- Confidence is a fixed score by row type and gap length, not a calibrated probability.
- Weakest areas: racket contact, ball in front of players or lettering, strong blur, and C12.
- For blurred balls the centre of the streak is given.
