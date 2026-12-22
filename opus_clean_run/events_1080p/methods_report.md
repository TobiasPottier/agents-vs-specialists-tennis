# Methods report: blind tennis event test (E01-E08)

- **Start:** 2026-12-22T19:21:44+0100
- **Finish:** 2026-12-22T19:31:24+0100
- **Elapsed:** 9 min 40 s wall clock, including extraction, development, frame review and report writing
- **Model:** Claude Opus 5.6 (claude-opus-5-6), run as a Claude Code agent
- **Tools:** ffmpeg/ffprobe, Python 3.12, NumPy, SciPy, OpenCV. The three Python libraries were installed from PyPI into a virtual environment in this workspace; nothing else was downloaded.
- **Inputs used:** the eight MP4s, inputs.csv and prompt.md only. No annotations, earlier results, match data or other folders were consulted.
- **Training overlap:** unknown. These are public broadcasts of well-known matches with player names on screen, so related footage or text may have been in the model's training data. No recalled match knowledge was used to place events.

## Input checks
All eight SHA-256 hashes matched inputs.csv. Fully decoded frame counts also matched: E01 360, E02 362, E03 362, E04 360, E05 300, E06 302, E07 300, E08 296. Frames were kept in source order at native rate, zero based.

## Automatic steps
1. Audio onset detection in two bands (1-4 kHz and 4-12 kHz).
2. Moving-ball candidates from a five-frame-window brightness difference at 1920x1080.
3. Constant-velocity linking of candidates into trajectories, plotted against the audio onsets.

These steps only proposed where to look. No event was accepted automatically. No trained ball detector was used.

## Individually reviewed decisions
All 91 events were placed by viewing consecutive source-frame crops around each candidate: 33 hits (8 of them serves) and 58 bounces. Longer gaps were checked with sampled frames, so a faint event there could have been missed.

- **Hits:** the frame nearest racket contact, using racket position and the change in ball path.
- **Bounces:** the frame nearest ground contact, using the end of the descent and the change in ball speed.
- **Between-frame contacts:** rounded to one integer frame by comparing motion on both sides.
- **Audio:** sound runs later than picture by a roughly constant amount per clip (about 1.5 to 4.5 frames). It was used only as a cross-check and to settle near ties; no timing shift was applied.

## Scope choice to be aware of
The prompt asks for every visible court bounce and does not exclude bounces outside the rally, so these are included and tagged at the start of the evidence text:

| Tag | Count |
|---|---|
| [pre-serve ball bounce] | 17 |
| [dead ball, after point] | 10 |
| untagged (serve and rally, including the first bounce after a net contact) | 64 |

If the reference labels cover rally play only, drop the tagged events before scoring. Ball bounces heard while the picture showed the crowd were excluded as off-screen. Net contacts were excluded.

## Uncertainty
- Confidence is a judgement, not a calibrated probability. Typical timing uncertainty is +/-1 frame.
- Least certain: E04 frame 40 (faint, hidden by the foot), E04 frame 340 (stray ball), E06 frame 272 (very low hop), E01 frame 0 (descent precedes the clip), E05 frame 44 (first frame after a cut).
- E07 frames 9, 23, 38 and 53 are close-up bounces with the contact point at or below the frame edge, supported by the ball path on both sides and by sound.
- Contacts falling almost midway between frames: E01 200, E03 225, E06 218, E07 203, E08 183.
- "near" and "far" refer to the main broadcast view, including for the E07 close-up.
