# Book Recommender System

This project builds a collaborative filtering recommender system for book ratings using Surprise and KNNBasic.

## What it does

- Loads Goodreads-style ratings data from `goodreads_ratings.csv`.
- Inspects the dataset and rating distribution.
- Removes invalid ratings outside the 1-5 range.
- Builds a Surprise `Dataset` and trains a `KNNBasic` recommender.
- Evaluates the model using RMSE.
- Predicts a rating for a specific user-book pair.
- Tries multiple hyperparameter settings to improve RMSE.

## Requirements

- Python 3
- pandas
- scikit-surprise

Install dependencies:

```bash
pip install pandas scikit-surprise
```

## Files

- `book_recommender.py`: Main project code.
- `goodreads_ratings.csv`: Input dataset.

## How to run

```bash
python book_recommender.py
```

## Notes

- The data must include `user_id`, `book_id`, and `rating` columns.
- Ratings are filtered to stay within the 1-5 scale expected by Surprise.
- The default model is `KNNBasic`, and the tuning step compares several `k` and `user_based` combinations.
