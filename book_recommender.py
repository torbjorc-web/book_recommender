import pandas as pd
from surprise import Reader, Dataset, KNNBasic
from surprise.model_selection import train_test_split
from surprise.accuracy import rmse

DATA_PATH = 'goodreads_ratings.csv'
USER_ID = '8842281e1d1347389f2ab93d60773d4d'
BOOK_ID_TARGET = '18007564'
RATING_SCALE = (1, 5)
TEST_SIZE = 0.2
RANDOM_STATE = 7


def load_data(path):
    df = pd.read_csv(path)
    required = {'user_id', 'book_id', 'rating'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    df = df[['user_id', 'book_id', 'rating']].dropna().copy()
    df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
    df = df.dropna(subset=['rating'])
    df['rating'] = df['rating'].astype(int)
    df = df[df['rating'].between(RATING_SCALE[0], RATING_SCALE[1])]
    return df


def build_dataset(df):
    reader = Reader(rating_scale=RATING_SCALE)
    return Dataset.load_from_df(df[['user_id', 'book_id', 'rating']], reader)


def train_model(data, algo_kwargs=None):
    algo_kwargs = algo_kwargs or {}
    trainset, testset = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    algo = KNNBasic(**algo_kwargs)
    algo.fit(trainset)
    predictions = algo.test(testset)
    score = rmse(predictions, verbose=False)
    return algo, trainset, testset, predictions, score


def tune_model(trainset, testset):
    grid = [
        {'k': 5, 'user_based': True},
        {'k': 10, 'user_based': True},
        {'k': 20, 'user_based': True},
        {'k': 30, 'user_based': True},
        {'k': 5, 'user_based': False},
        {'k': 10, 'user_based': False},
        {'k': 20, 'user_based': False},
        {'k': 30, 'user_based': False},
    ]
    results = []
    for params in grid:
        algo = KNNBasic(**params)
        algo.fit(trainset)
        preds = algo.test(testset)
        score = rmse(preds, verbose=False)
        results.append((score, params, algo))
    results.sort(key=lambda x: x[0])
    return results


def main():
    book_ratings = load_data(DATA_PATH)

    print(book_ratings.head())
    print(f'Dataset size: {book_ratings.shape}')
    print(book_ratings.dtypes)
    print(book_ratings['rating'].value_counts().sort_index())

    data = build_dataset(book_ratings)
    algo, trainset, testset, predictions, base_rmse = train_model(data)

    print(f'Baseline RMSE: {base_rmse:.4f}')
    print(predictions[0])
    print(algo.predict(USER_ID, BOOK_ID_TARGET).est)

    tuned = tune_model(trainset, testset)
    best_rmse, best_params, _ = tuned[0]
    print(f'Best RMSE: {best_rmse:.4f}')
    print(f'Best params: {best_params}')


if __name__ == '__main__':
    main()
