import os
import re
import pickle
import nltk

from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack

from flipkart_scraper import extract_flipkart_reviews

# Download NLTK data once at startup
for pkg in ("stopwords", "wordnet", "omw-1.4"):
    nltk.download(pkg, quiet=True)

app = Flask(__name__)

# ── Load ML artifacts ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model  = pickle.load(open(os.path.join(BASE_DIR, "fake_review_model.pkl"), "rb"))
tfidf  = pickle.load(open(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "rating_scaler.pkl"),    "rb"))

stop_words  = set(stopwords.words("english"))
lemmatizer  = WordNetLemmatizer()


# ── NLP helpers ───────────────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """Lowercase, strip non-alpha, remove stopwords, lemmatize."""
    text   = str(text).lower()
    text   = re.sub(r"[^a-z\s]", "", text)
    tokens = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words]
    return " ".join(tokens)


def predict_review(review: str, rating: float) -> dict:
    """Return prediction dict for a single review."""
    cleaned       = preprocess_text(review)
    review_tfidf  = tfidf.transform([cleaned])
    rating_scaled = scaler.transform([[rating]])
    final_input   = hstack([review_tfidf, rating_scaled])

    pred = model.predict(final_input)[0]
    prob = model.predict_proba(final_input)[0]

    return {
        "review":           review,
        "rating":           rating,
        "prediction":       "Fake Review" if pred == 1 else "Real Review",
        "real_probability": round(prob[0] * 100, 2),
        "fake_probability": round(prob[1] * 100, 2),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET", "POST"])
def home():
    results     = []
    error       = None
    product_url = ""

    if request.method == "POST":
        product_url = request.form.get("product_url", "").strip()

        if not product_url:
            error = "Please enter a valid Flipkart product URL."
        elif "flipkart.com" not in product_url:
            error = "That doesn't look like a Flipkart URL. Please paste a link from flipkart.com."
        else:
            try:
                reviews = extract_flipkart_reviews(product_url)
                if not reviews:
                    error = (
                        "No reviews could be extracted. Flipkart may be blocking "
                        "the scraper, or the product has no visible reviews yet."
                    )
                else:
                    results = [predict_review(item["review"], item["rating"]) for item in reviews]
            except Exception as exc:
                error = f"Something went wrong during scraping: {exc}"

    return render_template(
        "index.html",
        results=results,
        error=error,
        product_url=product_url,
    )


if __name__ == "__main__":
    app.run(debug=True)