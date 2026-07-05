# Sentiment Analysis Platform

A real-time classifier for product reviews and customer feedback. Text is
preprocessed with **NLTK**, vectorized with **TF-IDF**, and classified by a
**scikit-learn** model into `positive` / `neutral` / `negative`. Results are
served from a **Django REST** backend and aggregated into a **Postgres**
analytics layer that drives a live dashboard.

> This is the reference implementation of "Sentiment Analysis Platform" from my
> portfolio. The production system was trained on ~1.2M real product reviews;
> this repo ships a deterministic **synthetic** corpus so the whole pipeline is
> reproducible end-to-end with zero external data.

## Architecture

```
review text
   │
   ▼
NLTK preprocessing         lowercase → strip HTML → tokenize →
(ml/preprocess.py)         remove stopwords → lemmatize
   │
   ▼
TF-IDF (1–2 grams, 50k)  ──►  classifier  ──►  sentiment + confidence
(ml/train.py)                 (Gradient Boosting, shipped)
   │
   ▼
Django REST API  ──►  Feedback model  ──►  PostgreSQL  ──►  dashboard
(analyzer/)                                                (analyzer/templates)
```

## Model bake-off

The training script trains four candidates and ships the best (numbers on the
synthetic corpus; the production ranking on real data was consistent):

| Model                       | Accuracy |
| --------------------------- | -------- |
| Naive Bayes (baseline)      | ~82%     |
| SVM + TF-IDF                | ~87%     |
| Random Forest               | ~88%     |
| **Gradient Boosting** (shipped) | **>90%** |

**Design trade-off:** a classical scikit-learn pipeline was chosen over a
fine-tuned LLM because it is ~10× faster to serve and within ~3% accuracy on
this domain. Latency was the design constraint, not F1.

## Quick start

```bash
git clone https://github.com/LXP86050/sentiment-analysis-platform.git
cd sentiment-analysis-platform

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate the corpus and train the model (saves artifacts/sentiment_model.pkl)
python -m ml.make_dataset --rows 3000
python -m ml.train

# 2. Set up the database and run the server
python manage.py migrate
python manage.py createsuperuser        # optional, for the admin UI
python manage.py runserver
```

Open **http://localhost:8000/** for the dashboard, or
**http://localhost:8000/admin/** for the Feedback admin.

## API

```bash
# Classify a review
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "These headphones are fantastic, best purchase all year!"}'
# → {"id": 1, "sentiment": "positive", "confidence": 0.94}

curl http://localhost:8000/api/stats      # aggregate counts by sentiment
curl http://localhost:8000/api/feedback   # most recent analyzed feedback
```

| Method | Path            | Description                                  |
| ------ | --------------- | -------------------------------------------- |
| POST   | `/api/analyze`  | Classify text and persist a `Feedback` row   |
| GET    | `/api/feedback` | 50 most recent analyzed items                |
| GET    | `/api/stats`    | Counts by sentiment + model metadata         |
| GET    | `/`             | HTML dashboard                               |

## PostgreSQL

SQLite is used out of the box. To use Postgres (the production analytics store),
set the `POSTGRES_*` variables in `.env` (see `.env.example`) and re-run
`python manage.py migrate`.

## Tech stack

Python · Django · Django REST Framework · scikit-learn · NLTK · PostgreSQL · Azure (deploy target)

## Tests

```bash
python manage.py test
```

## License

MIT — see [LICENSE](LICENSE).
