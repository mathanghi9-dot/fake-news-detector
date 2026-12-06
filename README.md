# Fake News Credibility Detector

A web app that estimates whether a news headline or article looks real or fake. A machine learning model trained on the WELFake dataset scores the text, and the Streamlit app shows the result.

**Live app:** https://fake-news-detector-kmqksnnknyquuydturrszw.streamlit.app/

## How it works

1. `train_model.py` trains a TF-IDF and Logistic Regression model on the WELFake dataset and saves `model.pkl` and `vectorizer.pkl`.
2. `evaluate.py` measures accuracy on a held-out test set.
3. `app.py` loads the saved model and scores text entered in the browser.
4. `test_app.py` runs Pytest checks on prediction output and edge-case input.

## Results

- Test accuracy: 94.8% on 14,308 held-out articles

## Known limitations

- The model learns word patterns, not facts. It cannot verify whether a claim is true.
- Formal-sounding fake news can score as real. Example: a fabricated Antarctic Wi-Fi story scored as real.
- Short clickbait lines can score as real. Example: "doctors hate this one trick" scored about 91% real.
- Gibberish input scores as real (about 89%), because the model has no input check.
- At least one real article in the dataset is labeled fake (label 0), which affects training.
- Results are a statistical estimate from training data up to 2017, not a fact-check.

## Run it locally

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Run the tests

```
python -m pytest -v
```

## Built by

Mathanghi S
