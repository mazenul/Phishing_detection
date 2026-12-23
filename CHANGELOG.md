# Changelog

All notable changes to this project are recorded here, newest first.

## 2026-12-24: professional update

Other people can set up the extension and train the models. The models and their predictions are unchanged.

### Added

- README with setup, API and model results
- `docs/dataset-features.md`, which explains every useful feature
- Extension icons in four sizes
- MIT license and `.gitignore`

### Changed

- `extension/icon/` is now `extension/icons/`, the name the code already used
- Reports moved to `docs/`: `project-report.txt` and `lightgbm-report.txt`
- Popup text is easier to read

### Fixed

- Training and analysis scripts use paths inside the project instead of one personal computer
- The README named XGBoost, but the model is LightGBM

### Removed

- `ML/information about the dataset.txt`, a saved chat transcript, replaced by the feature guide
- `ML/details.txt`, which was empty
- Python cache files and personal tool settings

### Still open

- Some genuine pages with longer addresses, such as GitHub profiles, are rated Unsafe. Better training data is needed

---

## How to use this file

Add a new section at the top for each update, with the date and a short list under **Added**, **Changed**, **Fixed** or **Removed**.
