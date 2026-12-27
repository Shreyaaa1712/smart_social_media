# Smart Social Media Post Detector

A Flask web application that classifies social media posts as **Negative**, **Neutral**, or **Positive** using TF-IDF vectorization, negation-aware NLTK preprocessing, and a Logistic Regression model.

## Features

- Negation-aware NLP preprocessing (contraction expansion, negation scope flipping with antonyms, lemmatization)
- TF-IDF (unigrams + bigrams) + Logistic Regression classifier (`97.65%` accuracy)
- Class probability bars and detected keyword highlights

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

To retrain the model from `data.csv`:

```bash
python model.py
```

## Deployment

### Vercel
Includes `vercel.json` and `.python-version` (`3.12`). Import this repository in Vercel or deploy with the Vercel CLI (`vercel --prod`).

### Render
Includes `render.yaml` and `Procfile`. Create a new **Blueprint** or **Web Service** on Render connected to this repository.
