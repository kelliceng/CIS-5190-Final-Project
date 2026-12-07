# Experimental confidence-adaptive blend

Copied from `submissions/09_12-06_final/model.py` (45.99 m leaderboard configuration). The original model and checkpoint are unchanged.

Only the final retrieval/regression mixing is adaptive: a confidence score combines median distance from the nearest reference to the other four top-five references (80%) with the top-one/top-two similarity margin (20%). The retrieval share varies from 0.50 to 0.90. These are **untuned starting values**; there is no measured performance improvement yet.

Set `ADAPTIVE_ENABLED = False` near the top of `model.py` to restore the original constant `RETRIEVAL_WEIGHT = 0.7`. No retraining is necessary; reuse the original `model.pth` checkpoint.

To evaluate from the repository root, using the existing checkpoint and validation CSV:

```bash
python eval_project_a.py \
  --model submissions/10_12-07_adaptive/model.py \
  --preprocess submissions/10_12-07_adaptive/preprocess.py \
  --weights /path/to/original/model.pth \
  --csv val/metadata.csv
```

Compare with the same validation set and weights used for the fixed 70/30 blend. Do not infer leaderboard improvement from these untested settings.
