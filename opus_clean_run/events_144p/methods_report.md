# SPOT8 event detection: methods report

**Timing (local, UTC+1):** start 2026-12-22 20:06:50, finish 20:15:13 (8 min 23 s, including development and review). This report was written just afterwards. The prompt and frame counts had been read during the first task.

**Model and tools:** Claude Opus 5.6 (`claude-opus-5-6`) in Claude Code; FFmpeg, Python 3.12, OpenCV, NumPy, SciPy. No pretrained detector, and nothing was trained for this task.

**Training overlap:** unknown. The clips show well-known professional matches with names on the scoreboards, so Claude may have seen related material in general training. No match knowledge was used to place events.

**Inputs:** only E01-E08, inputs.csv and prompt.md. All hashes and frame counts matched before analysis. Native order and rate were kept.

## Automatic steps
- Motion-only images, linking of small moving spots into tracks, and path fitting.
- Sharp-sound detection on each clip's own audio track. **Audio was used as evidence.** If the test is meant to be video only, take this into account.

## Individually reviewed decisions
All 60 events were chosen by the model from enlarged frames, tracks and audio; none was accepted automatically. Sound appeared to lag the picture by about 1 frame in E06-E08 and 2-3 frames in E01-E05. That was allowed for when weighing audio, and no fixed shift was applied to the final frames.

## Output: 60 events (33 hits, of which 8 serves; 27 bounces)
E01 6, E02 8, E03 7, E04 8, E05 6, E06 11, E07 7, E08 7.

## Limits
- There is no ground truth, so accuracy is unknown. Confidence values are judgements.
- At 256x144 the ball is often invisible, especially in the far court. Hits are more reliable than bounces.
- 22 events have confidence below 0.5, all bounces. Several of these are inferred from timing between hits, as their evidence text says, and could be several frames out or wrong.
- Left out: the ball bouncing before the serve in E07, balls ending in the net (E01, E06, probably E03), and any landing after the last hit in E08, where no evidence was found.
