"""
flipkart_scraper.py
-------------------
Scrapes verified-purchase reviews from a Flipkart product page using Selenium.
The ML prediction logic lives in app.py; this module only handles extraction.
"""

import re
import time

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager


# ── Driver setup ──────────────────────────────────────────────────────────────
def _build_driver() -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    options.add_argument("--start-maximized")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    service = Service(ChromeDriverManager().install())
    driver  = webdriver.Chrome(service=service, options=options)
    # Mask the webdriver property so Flipkart's bot-detection is less likely to trigger
    driver.execute_cdp_cmd(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"},
    )
    return driver


# ── URL helpers ───────────────────────────────────────────────────────────────
def _build_review_url(product_url: str) -> str:
    """Convert a Flipkart product page URL to its review page URL."""
    if "/product-reviews/" in product_url:
        return product_url

    base         = product_url.split("?")[0]
    review_base  = base.replace("/p/", "/product-reviews/")
    pid_match    = re.search(r"pid=([^&]+)", product_url)

    if pid_match:
        return f"{review_base}?pid={pid_match.group(1)}"
    return review_base


# ── Skip-word filter ──────────────────────────────────────────────────────────
_SKIP = {"Review for:", "Helpful", "Verified Purchase", "READ MORE", "REPORT ABUSE"}
_RATING_RE  = re.compile(r"\b([1-5](?:\.0)?)\b")
_STAR_LINE  = re.compile(r"^[1-5](?:\.0)?$")


def _parse_card(card_text: str) -> dict | None:
    lines = [line.strip() for line in card_text.split("\n") if line.strip()]

    rating = 5.0
    review_lines = []

    skip_patterns = [
        "Review for:",
        "Helpful",
        "Verified Purchase",
        "READ MORE",
        "REPORT ABUSE"
    ]

    for line in lines:
        if any(skip in line for skip in skip_patterns):
            continue

        if re.search(r"[A-Za-z ]+,\s*[A-Za-z ]+", line):
            continue

        if re.search(r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|month|year|ago)", line):
            continue

        rating_match = re.search(r"\b([1-5]\.0)\b", line)
        if rating_match:
            rating = float(rating_match.group(1))
            line = re.sub(r"\b[1-5]\.0\b", "", line)

        line = re.sub(r"^[•\s]+", "", line).strip()

        if len(line.split()) >= 3:
            review_lines.append(line)

    review_text = " ".join(review_lines)
    review_text = re.sub(r"\s+", " ", review_text).strip()

    if 25 <= len(review_text) <= 600:
        return {
            "review": review_text,
            "rating": rating
        }

    return None
# ── Main extraction function ──────────────────────────────────────────────────
def extract_flipkart_reviews(product_url: str, max_reviews: int = 20) -> list[dict]:
    review_url = _build_review_url(product_url)
    print(f"[scraper] Review URL: {review_url}")

    driver = _build_driver()
    reviews = []
    seen = set()

    try:
        for page in range(1, 3):
            paged_url = (
                review_url + f"&page={page}"
                if "?" in review_url
                else review_url + f"?page={page}"
            )

            print(f"[scraper] Opening page {page}: {paged_url}")
            driver.get(paged_url)

            time.sleep(6)

            cards = driver.find_elements(
                By.XPATH,
                "//div[contains(., 'Review for:') and contains(., 'Verified Purchase')]"
            )

            print(f"[scraper] Page {page}: found {len(cards)} card(s).")

            for card in cards:
                parsed = _parse_card(card.text.strip())

                if parsed and parsed["review"] not in seen:
                    seen.add(parsed["review"])
                    reviews.append(parsed)

                    if len(reviews) >= max_reviews:
                        break

            if len(reviews) >= max_reviews:
                break

    finally:
        driver.quit()

    print(f"[scraper] Returning {len(reviews)} unique review(s).")
    return reviews

# ── CLI entry-point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    import pickle
    from scipy.sparse import hstack

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    _model   = pickle.load(open(os.path.join(BASE_DIR, "fake_review_model.pkl"), "rb"))
    _tfidf   = pickle.load(open(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"), "rb"))
    _scaler  = pickle.load(open(os.path.join(BASE_DIR, "rating_scaler.pkl"),    "rb"))

    def _quick_predict(review_text: str, rating: float) -> dict:
        vec   = _tfidf.transform([review_text])
        r_sc  = _scaler.transform([[rating]])
        inp   = hstack([vec, r_sc])
        pred  = _model.predict(inp)[0]
        prob  = _model.predict_proba(inp)[0]
        return {
            "prediction":       "Fake Review" if pred == 1 else "Real Review",
            "fake_probability": round(prob[1] * 100, 2),
            "real_probability": round(prob[0] * 100, 2),
        }

    url     = input("Enter Flipkart product URL: ").strip()
    results = extract_flipkart_reviews(url)

    print("\nAnalysis Results\n" + "─" * 80)
    for i, item in enumerate(results, 1):
        r = _quick_predict(item["review"], item["rating"])
        print(f"\n#{i}")
        print(f"Rating     : {item['rating']}")
        print(f"Review     : {item['review']}")
        print(f"Prediction : {r['prediction']}")
        print(f"Fake %     : {r['fake_probability']}")
        print(f"Real %     : {r['real_probability']}")
        print("─" * 80)