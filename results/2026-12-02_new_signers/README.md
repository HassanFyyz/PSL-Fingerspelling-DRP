# Phase 2: new signers and a different day (recorded 1–2 Dec 2026)

**Recordings** (capture page, same webcam set-up as our 13 Nov takes; 30 static letters; ش also
recorded and left out): Affan and Remu, friends, 10 takes per letter (300 static takes each);
Abdullah again on 2 Dec, 5 takes per letter (150), 19 days after the 13 Nov session. All takes
were added (`add_calibration.py --force`): the label check flagged 14–40% of takes, but its model
(trained partly on wrong sheet labels) is simply wrong that often on new people, and the flagged
letters were checked against the official signs by eye (ک, ب, پ: the friends sign them correctly).

**Models**, exactly as shipped on 23 Nov (#32): *public* = our takes to 23 Nov + the 523 sheet
pictures that pass the label check; *private* = Kamran's 2,322 images + our takes, no sheets.
`phase2_eval.py`, SVM (the website's model type) and ExtraTrees, seed 0. Tests defined before the run.

## 1. Strangers (accuracy %, people in no model's training)

| model | Affan, SVM | Remu, SVM | Affan, ExtraTrees | Remu, ExtraTrees |
|---|---|---|---|---|
| **public** (website) | **86.4** | **82.7** | 85.0 | 80.0 |
| **private** | 84.7 | 79.0 | 84.0 | 77.7 |
| old public, all sheets (before 23 Nov) | 83.7 | 80.0 | 87.0 | 79.3 |
| Kamran's images only | 61.1 | 63.3 | 63.5 | 66.3 |
| **private + the other friend** | **88.0** | **88.3** | **92.4** | **82.7** |

- **New people recorded on our set-up get 79–86% right with the shipped models.** Kamran's
  images alone score only 61–63% on webcam takes. (The earlier 64–71% "Kamran-picture" figures
  were not stranger tests: his images show the same five signers as the video holds.)
- **Adding one more person helps most:** +3 to +9 points. One friend fixes whole letters for
  the other: Affan's ک 0% → 100% with Remu in training; Remu's ب 20% → 100% with Affan.
- **Cleaning the sheets helps again** (public vs old public, SVM): +2.7 and +2.7 points.
- **Weakest letters for strangers** (public, SVM, both friends): ک 0%, د 45%, گ 45%, ذ 50%, ء 55%.
  The friends sign ک correctly (index and middle up, a V). Two causes:
  - our features ignore which way the hand points, so a V pointing down (some of Kamran's پ
    pictures) looks like ک;
  - the friends hold the unused ring finger differently (sideways, not folded down), and only
    more people teach the model that this finger does not matter.
  Kamran's پ folder also has a few open-palm pictures (one signer), which pull ب towards پ.

## 2. A different day (Abdullah, 2 Dec; his 13 Nov takes are in training)

| model | SVM | ExtraTrees |
|---|---|---|
| private | 88.0 | 93.3 |
| public | 89.3 | 89.3 |
| Kamran's images only (his hand not inside) | 73.3 | 85.3 |

**Calibration holds after 19 days:** 88–93%, against 92–97% within the same sitting (Nov).

## 3. How many takes does a new user need? (private + k of the friend's takes per letter, tested on their last 5 takes)

| own takes per letter | Affan, SVM | Remu, SVM | Affan, ExtraTrees | Remu, ExtraTrees |
|---|---|---|---|---|
| 0 | 86.8 | 80.0 | 85.4 | 76.7 |
| 1 | 92.7 | 88.7 | 89.4 | 82.0 |
| 3 | 97.4 | 94.7 | 92.7 | 90.7 |
| 5 | 98.7 | 97.3 | 96.7 | 97.3 |

**One take per letter adds 4–9 points; three takes reach 91–97%.** These calibration and test
takes come from the same sitting, so they are an upper bound.

## 4. Quick check: adding which way the hand points

Six extra numbers (up/down direction of the palm and each finger; unaffected by left/right hand):

| model, SVM | Abdullah 2 Dec | Affan | Remu |
|---|---|---|---|
| public | 89.3 → **92.7** | 86.4 → **88.0** | 82.7 → **86.0** |
| private | 88.0 → **94.7** | 84.7 → **85.7** | 79.0 → **81.7** |

+1 to +7 points everywhere (ExtraTrees too, `updown_features.csv`). It does not fix ک for the
friends on its own (the ring-finger difference). Not yet in the website.

## 5. With more people, what should the shipped model train on? (`sheets_with_more_people.csv`)

Each friend tested in turn; training = our takes + the other friend + Abdullah 2 Dec (everyone else), plus:

| training | Affan, SVM | Remu, SVM | Affan, ExtraTrees | Remu, ExtraTrees |
|---|---|---|---|---|
| **everyone else's webcam takes only** | **92.7** | **91.0** | **93.7** | **90.0** |
| + cleaned sheets | 91.0 | 87.0 | 91.0 | 89.0 |
| + all sheets | 90.0 | 84.7 | 93.0 | 89.3 |
| + Kamran's images | 88.7 | 88.7 | 92.7 | 83.0 |
| + Kamran + cleaned sheets | 87.7 | 87.3 | 91.7 | 82.0 |

**With takes from several people on our webcam set-up, the takes alone are best;** the sheets
(wrong labels) and Kamran's studio images (other conditions) lower accuracy. The public model is
rebuilt on everyone's takes only (`export_geometry_model.py --no-video`): 1,042 takes, 4 people,
JS parity 0 mismatches. It no longer needs Kamran's images, so there is no separate private model.
Caveat: two test people, one webcam set-up; other cameras may still benefit from varied data.

## 6. Which training source helps on true strangers? (`training_sources_on_strangers.csv`)

Three strangers (Affan, Remu, and a class fellow recorded 2 Dec and used as a test only, never
added to the data). Training uses only data from before 1 Dec, so no friend is in it.

| training | Affan | Remu | class fellow | mean (SVM) |
|---|---|---|---|---|
| **our takes only (2 people, 291 takes)** | **88.4** | **82.7** | **80.0** | **83.7** |
| + cleaned sheets | 86.4 | 82.7 | 76.7 | 81.9 |
| + all sheets | 83.7 | 80.0 | 67.8 | 77.2 |
| + Kamran's images | 84.7 | 79.0 | 75.0 | 79.6 |
| Kamran's images only | 61.1 | 63.3 | 62.8 | 62.4 |
| sheets only | 38.9 | 43.3 | 37.2 | 39.8 |

**Clean webcam takes are what make the model work on new people.** Neither the sheets nor Kamran's
images add accuracy on webcam strangers for the SVM (ExtraTrees: same pattern, except the class
fellow, where cleaned or all sheets add 2–4 points).

## Files

`../../phase2_eval.py` (`PSL_KAMRAN_DIR=~/Desktop/train python phase2_eval.py`), `scores.csv`,
`calibration_amount.csv`, `per_letter.csv`, `updown_features.csv`, `sheets_with_more_people.csv`.
