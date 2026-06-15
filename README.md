# Flipkart Fake Review Detector

This project detects fake or real product reviews using NLP and Machine Learning.

## Features

- Extracts visible Flipkart reviews using Selenium
- Cleans and preprocesses review text
- Uses TF-IDF feature extraction
- Uses rating as an additional feature
- Classifies reviews as Real, Suspicious, or Fake
- Flask web interface for live review analysis

## Tech Stack

- Python
- Flask
- Selenium
- BeautifulSoup
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt