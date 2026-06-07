# Browser Upload Note

Use this folder when uploading files through the GitHub website.

GitHub's browser upload interface rejected one file above 25 MB:

```text
models/data1_hybrid_voting.joblib
```

That optional deployed model has been removed from this browser-safe copy. The web app still runs because it loads available model files dynamically.

Available `data1.csv` models in this upload-safe version:

- XGBoost
- Random Forest
- KNN

The local/full package still contains the full model set.
