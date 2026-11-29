# GPU demo verification — 2026-11-29

Run: appt-results-20261129-041839; training commit a5bfab83e4e103cc4500de7fce969ef453c680ce.

The user supplied a screenshot of the Kaggle verification cell showing both "fine-tune DEMO VERIFIED" and "frozen DEMO VERIFIED". The cell loads the saved best.pt for each mode, predicts the two held-out IDs, and checks prediction equality and absolute score difference < 1e-4 against test_predictions.json. The screen shows CUDA, epochs 1 and 6, respectively.

| ID | Label | Mode | Prediction | Screenshot P(correct) | Saved prediction P(correct) |
|---|---:|---|---:|---:|---:|
| small-00009 | 1 | fine-tune | 0 | 0.4545265734195709 | 0.4545265734195709 |
| small-00010 | 1 | fine-tune | 0 | 0.45445379614830017 | 0.4544537365436554 |
| small-00009 | 1 | frozen | 1 | 0.9101747274398804 | 0.9101747274398804 |
| small-00010 | 1 | frozen | 1 | 0.9641672372817993 | 0.9641671180725098 |

The screenshot values are manually transcribed, not exported demo JSON. The saved scores were read directly from the verified prediction files. All differences are within the specified tolerance. The demo verifies repeatability of these predictions, not general correctness. Both examples have ground-truth label 1.

Evidence: [fine-tune predictions](results/kaggle_20261129_041839/fine-tune/test_predictions.json), [frozen predictions](results/kaggle_20261129_041839/frozen/test_predictions.json), [demo script](demo.py), [Kaggle notebook](https://www.kaggle.com/code/katelynn1906/nt521/edit).

Pending: durable backup of both GPU checkpoints and exported demo JSON. The downloaded evidence ZIP excluded .pt files; the live Kaggle session is not durable storage. No checkpoint binary has been independently inspected on Windows. Do not upload large weights to GitHub.
