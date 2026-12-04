# Word-level 1 − CER on PSL-CFRT videos (3 Dec 2026)

The group's metric (PSL-CFRT paper: 63.16%, YOLOv8x; ICIT 2026 paper: 62.08%, YOLOv11x),
measured with our static-letter SVM on the PSL-CFRT word videos.

## What the papers say (checked in the PDFs)

- Each signer was filmed from one angle: signers 1–3 front, signers 4 and 5 at ±45°.
- The 2,913 labelled frames were split 70:30 **by frame**, not by video or signer; 202 of 280
  videos were the test set. Which videos is not given.
- No word list: a letter is kept if predicted ≥10 frames in a row (ICIT Algorithm-1).
- CER = edit distance / N. PSL-CFRT: N = max(true, output). ICIT: N = true length.
- No score is given for static-letter words or per letter, only overall and front/tilted.

## Set-up

- Test: the 47 videos of the 10 words made only of static letters (the headline), and all
  218 videos (dynamic letters always count as errors for us).
- Letters found by motion (SOFI Algorithm 2), no help from the true spelling.
- Training: T = our webcam takes; K = Kamran's images (frames of these same videos and
  signers, as in the papers' frame split); S = cleaned video holds of the PSL-CFRT signers,
  leaving out **every video of the test word**.
- Nothing is tuned on the test videos; word-list settings are the browser's.

## Results, 10 static words, no word list (`summary.csv`, `step2_summary.csv`)

| training | one frame per letter | + up/down | + up/down, majority over the hold |
|---|---|---|---|
| T | 44.0 / 51.9 | 44.9 / 52.7 | 48.3 / 55.6 |
| T+S | 52.7 / 59.3 | 52.7 / 59.3 | 56.0 / 62.2 |
| T+K | 57.0 / 63.1 | 56.0 / 62.2 | 57.0 / 63.1 |
| T+K+S | 58.5 / 64.3 | 59.4 / 65.1 | **62.8 / 68.0** |

Each cell: 1 − CER % with N = true length (ICIT) / N = max (PSL-CFRT).
Best, 95% bootstrap interval over videos: 62.8% (56.3–69.2).

- **Step 1.** The pseudo-labelled ("known") boundaries score *lower* than motion-found
  ones; they are the same misplaced holds found in the sheet audit. Error count, best
  one-frame model: 40 wrong letters, 34 extra, 12 missed out of 207.
- **Step 2.** Majority over the 11 frames adds about 3 points everywhere
  (+3.4, 95% interval +1.0 to +6.1, T+K+S + up/down). Averaging scores does not help.
- **Step 3.** Adding the cleaned holds of the same signers: +8.7 points (T → T+S).
- **Step 4.** Up/down features: 0 to +1 point here. Front vs tilted (best): 59.8 vs 68.0 —
  no drop, against 67.84 → 48.07 for the papers' YOLO.
- All 54 words, best one-frame model: 46.9 / 51.4 (dynamic letters unrecognised).
- With the word list (our full system): 88–97% 1 − CER; not comparable with the papers.

The majority read-out and up/down features were picked after seeing these 47 videos
(24 settings tried), so the best number is slightly optimistic; the interval overlaps 62%.

## Round 2 (4 Dec): fewer extra letters, more training frames (`round2.py`)

Same 47 videos and rules. Step 1 = how letters are cut out of the video; step 2 = training
on 10 frames from the settled middle of every webcam take instead of one.

| training | holds + majority (before) | + merge repeats | frame runs, K = 10 | frame runs + 10 frames per take |
|---|---|---|---|---|
| T (webcam only: new signers) | 48.3 / 55.6 | 58.9 / 61.2 | 61.4 / 63.0 | **64.7 / 66.7** |
| T+S (no Kamran) | 56.0 / 62.2 | 70.5 / 71.0 | 75.8 / 76.9 | **78.7 / 79.5** |
| T+K+S | 62.8 / 68.0 | 76.8 / 77.5 | 84.1 / 84.5 | **85.0 / 85.4** |

1 − CER % (N = true / N = max), no word list. 95% intervals over videos for the last
column: T 58.6–71.0, T+S 73.0–83.9, T+K+S 78.8–90.3.

- **Merge repeats**: two neighbouring identical letters become one. 3 of the 54 dictionary
  words have a doubled letter (آئی یونٹ، الحبیب بنک، حبیب بنک); none of the 10 test words do,
  so on the full dictionary this rule would cost one letter in those three words.
- **Frame runs** (the ICIT paper's Algorithm-1): predict every frame, write a letter when the
  same letter is predicted K frames in a row, merge repeats. K was chosen by
  leave-one-word-out over the 10 words from 3–20; it came out as **10 for every word**, the
  paper's own value.
- **Drop unsure holds** (agreement share q, chosen the same way) did not beat merge repeats.
- **10 frames per take** adds 1–3 points with frame runs, nothing with holds.
- Front / tilted with frame runs, 10 frames per take: T 72.0 / 52.0, T+S 87.9 / 62.7,
  T+K+S 90.2 / 76.0. With frame runs, tilted views cost more again (papers' YOLO:
  67.84 / 48.07).
- Not done: training on all 11 frames of the video holds (needs every video copied over).

## Files

`run.py` (steps 1, 3, 4), `extract_windows.py` + `step2.py` (step 2), `_common.py`,
`per_clip.csv`, `summary.csv`, `step2_per_clip.csv`, `step2_summary.csv`; round 2: `take_frames.py`,
`extract_all_frames.py`, `round2.py`, `round2_summary.csv`, `round2_chosen_settings.csv`, `round2_per_clip.csv`.
The frame landmarks (`scratch/hold_windows.npz`) are not committed.
