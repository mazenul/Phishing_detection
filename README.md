# SurfShield: phishing detection for Chrome

A Chrome extension that rates every website you open, using two models that run on your own computer: a LightGBM classifier and a character-level Transformer.

<img src="docs/images/popup.png" alt="SurfShield popup with a risk score of 94 and the verdict Unsafe" width="320">

## Features

- **Automatic check:** the toolbar icon and badge show the risk score of the current page
- **Check before you click:** right-click any link and choose **Check link with SurfShield**
- **Full breakdown:** the popup shows the result of each model and how confident it is
- **Runs locally:** URLs are sent only to a server on your own computer. To collect page features, that server also contacts the website being checked

## How it works

```mermaid
flowchart LR
    A[Chrome extension] -->|URL| B[FastAPI server]
    B --> C[Transformer<br>reads the characters]
    B --> D[LightGBM<br>49 features]
    C --> E[Weighted fusion]
    D --> E
    E -->|risk score 0-100| A
```

Each model returns a phishing probability. The more certain a model is, the more its answer counts. If LightGBM cannot collect its features, the result uses the Transformer alone.

| Score | Verdict |
| --- | --- |
| 0 to 35 | Safe |
| above 35, up to 69 | Suspicious |
| above 69 | Unsafe |

## Setup

You need Python 3.10 or newer and Google Chrome.

1. Install the packages and start the server:

   ```bash
   cd server
   pip install -r requirements.txt
   python -m uvicorn main:app --host 127.0.0.1 --port 8000
   ```

   On Windows you can double-click `server/start_server.bat` instead of running the last command.

2. Open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked** and select the `extension` folder.

Keep the server running while you browse.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check that the server is running |
| `POST` | `/predict` | Rate a URL. Body: `{"url": "https://example.com"}` |

## Model results

LightGBM, 5-fold stratified cross-validation on 208,862 balanced samples:

| Metric | Score |
| --- | --- |
| Accuracy | 99.00% |
| Precision | 99.47% |
| Recall | 98.52% |
| ROC-AUC | 99.78% |

![Transformer training curves](docs/images/training_curves.png)

These numbers describe the training dataset. On live websites the score can be wrong: longer addresses on genuine sites, such as GitHub profile pages, can be rated Unsafe. Treat the verdict as a hint, not as proof.

## Project structure

```
├── extension/   Chrome extension (Manifest V3)
├── server/      FastAPI server, feature extraction and score fusion
├── DL/          Transformer: training script, weights, vocabulary, dataset
├── ML/          LightGBM: training and analysis scripts, model, dataset
└── docs/        Detailed reports and feature descriptions
```

More detail: [project report](docs/project-report.txt), [LightGBM report](docs/lightgbm-report.txt) and [dataset features](docs/dataset-features.md).

## Train the models again

```bash
pip install xgboost matplotlib   # needed by the analysis and training scripts
python ML/train_lightgbm.py
python DL/phishing_transformer.py
```

Both scripts overwrite the saved model.

## Changes

See [CHANGELOG.md](CHANGELOG.md) for what changed and why.

## License

The code is available under the [MIT License](LICENSE). The datasets keep the terms of their original sources.
