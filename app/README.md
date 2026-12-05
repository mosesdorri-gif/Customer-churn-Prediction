# Churn risk explorer (Streamlit app)

An interactive demo of the churn model. Move the sliders for a customer's activity, balance, income, tenure and
profile, and the app shows:

- the **churn probability** and a **churn / stay verdict** using the tuned decision threshold from the notebook
- **why**: the ten features pushing this customer's risk up or down (exact SHAP values for CatBoost,
  coefficient × value for logistic regression)
- **what if**: how the probability changes as you sweep one input, and where the verdict flips
- **about the model**: test-set scores, how the features are built, and the `risk_score` leakage caveat

The app takes the raw dataset columns and applies the notebook's feature engineering itself (dates become account
age and days since last active, the address becomes a district, money columns are log-transformed).

## Files

```
app/
├── streamlit_app.py              # the app
├── churn_features.py             # feature engineering, model-file format, explanations (shared with the notebook)
├── train_demo_model.py           # trains a model file without running the notebook
├── make_synthetic_churn_data.py  # synthetic data with the real dataset's columns, for demos and tests
├── requirements.txt
└── models/churn_model.joblib     # the model file the app loads (you create it, see below)
```

## 1. Create the model file

**From the real data (recommended).** Run `ML_P_1_improved.ipynb` to the end. The last cell writes
`models/churn_model.joblib` (and downloads it in Colab). Copy it to `app/models/churn_model.joblib`.

The file holds the fitted model, its threshold, the snapshot date, the slider ranges and category lists, and the
test metrics. It stores aggregates only, never individual customer rows, but it does reveal the dataset's category
names and value ranges, so decide whether you're comfortable committing it to a public repository.

**Without the notebook.** `train_demo_model.py` repeats the notebook's preprocessing and threshold tuning for one
model with fixed hyperparameters:

```bash
cd app
python train_demo_model.py --data /path/to/bank_churn_dataset.csv          # CatBoost on the real data
python train_demo_model.py --data /path/to/bank_churn_dataset.csv --model lr
python train_demo_model.py --synthetic                                     # synthetic data, about a minute
```

If the app starts with no model file it offers a button that trains a synthetic demo model. A model trained on
synthetic data shows a "demo mode" banner.

## 2. Run locally

From the repository root:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Open http://localhost:8501. Set `CHURN_MODEL_PATH` to load a model file from somewhere else.

The model file must be loaded with the same major versions of scikit-learn and CatBoost it was saved with (the
About tab shows them). If you train in Colab, pin those versions in `requirements.txt`.

## 3. Deploy

### Streamlit Community Cloud (free, easiest)

1. Commit `app/models/churn_model.joblib` and push to GitHub.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Pick this repository and branch, and set the main file path to `app/streamlit_app.py`.
   `app/requirements.txt` and the theme in `.streamlit/config.toml` are picked up automatically.
4. Optionally choose a custom subdomain (e.g. `bank-churn-explorer.streamlit.app`) and put the link in the main README.

Free apps go to sleep after a stretch with no visitors; the next visitor clicks a button to wake it, which takes
under a minute.

### Hugging Face Spaces

Hugging Face has deprecated its built-in Streamlit SDK, so use a Docker Space:

1. Create a Space at https://huggingface.co/new-space, choose SDK **Docker** and the **Streamlit** template.
2. Replace the template's files with `app/`, `.streamlit/` and this `Dockerfile`:

   ```dockerfile
   FROM python:3.12-slim
   WORKDIR /code
   COPY app/requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 8501
   CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
   ```

3. Keep `sdk: docker` and `app_port: 8501` in the front matter of the Space's `README.md`, then push. The Space
   builds the image and serves the app.

## About `risk_score`

`risk_score`, `risk_segment` and `cluster_group` look like outputs of another model. If they were computed with
information from after a customer churned, they leak the answer and the scores are optimistic. The app keeps them
as inputs (they're part of the trained model), groups them under a warning in the sidebar, colours them orange in
the importance chart, and explains the concern in the About tab. To train without them, set
`DROP_SUSPECT_FEATURES = True` in the notebook before exporting: the app works with either model.
