# Deploy To Streamlit Community Cloud

This folder is the deploy-ready web version. It excludes raw source archives that are not needed at runtime.

This browser-upload-safe copy also excludes `models/data1_hybrid_voting.joblib` because GitHub's web upload interface rejects files larger than 25 MB. The deployed app still has Random Forest, XGBoost, and KNN for `data1.csv`, and keeps the smaller hybrid models for the other datasets.

## Why the Deploy Button Failed

The local Streamlit Deploy button cannot deploy a folder that is not connected to a remote GitHub repository. Streamlit Cloud deploys from GitHub.

## Deploy Steps

1. Create a new GitHub repository.
2. Upload the contents of this folder to that repository.
3. Go to Streamlit Community Cloud.
4. Click `Create app`.
5. Select the GitHub repository.
6. Set the main file path to:

```text
app.py
```

7. Deploy.

## Required Files

These files must be present in GitHub:

- `app.py`
- `requirements.txt`
- `src/`
- `data/raw/`
- `data/source_notes.md`
- `models/`
- `results/`
- `.streamlit/config.toml`

## Do Not Upload

Do not upload `data/sources/`. It contains large original source files and is not needed by the app at runtime.

## If GitHub Rejects Large Files

GitHub blocks individual files above 100 MB. This deploy folder removes that problem. The remaining model files are below that individual-file limit.

GitHub's browser uploader can also reject files above 25 MB. If using browser upload, use this folder:

```text
part_b_practical_v5_web_deploy_browser_upload
```

If using command-line `git push`, the fuller deploy folder may be used because the removed file is below GitHub's 100 MB hard limit.

## App Type

This is the web dashboard version only. The mobile-app version is separate.
