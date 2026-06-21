import pandas as pd
from surprise import Reader, Dataset, KNNBasic
from surprise.model_selection import train_test_split
from surprise.accuracy import rmse

# ============== DATA LOADING AND CLEANING ==============
def load_and_clean_data(filepath):
    """Load book ratings and filter out invalid ratings (0 or out of 1-5 range)."""
    book_ratings = pd.read_csv(filepath)
    
    # Task 1: Inspect dataset
    print("=== TASK 1: Dataset Inspection ===")
    print(book_ratings.head())
    print(f"Dataset size: {book_ratings.shape}")
    print(f"Data types:\n{book_ratings.dtypes}")
    print(f"\nColumn info:")
    book_ratings.info()
    
    # Task 2: Rating distribution
    print("\n=== TASK 2: Rating Distribution ===")
    print("Before filtering:")
    print(book_ratings['rating'].value_counts().sort_index())
    
    # Task 3: Filter invalid ratings
    print("\n=== TASK 3: Filter Invalid Ratings ===")
    invalid_count = len(book_ratings[book_ratings['rating'] == 0])
    print(f"Removing {invalid_count} ratings with value 0")
    
    book_ratings = book_ratings[book_ratings['rating'].between(1, 5)]
    print(f"After filtering: {len(book_ratings)} rows")
    print("After filtering:")
    print(book_ratings['rating'].value_counts().sort_index())
    
    # Handle potential missing values
    book_ratings = book_ratings.dropna()
    book_ratings['rating'] = book_ratings['rating'].astype(int)
    
    return book_ratings

# ============== SURPRISE DATASET PREPARATION ==============
def prepare_surprise_dataset(book_ratings):
    """Prepare data for Surprise library."""
    print("\n=== TASK 4: Create Surprise Reader ===")
    reader = Reader(rating_scale=(1, 5))
    print(f"Reader created with rating scale: {reader.rating_scale}")
    
    print("\n=== TASK 5: Load into Surprise Dataset ===")
    rec_data = Dataset.load_from_df(
        book_ratings[['user_id', 'book_id', 'rating']], 
        reader
    )
    print("Dataset loaded successfully")
    
    return rec_data

# ============== TRAIN-TEST SPLIT ==============
def split_data(rec_data, train_size=0.8, random_state=7):
    """Split data into training and test sets."""
    print("\n=== TASK 6: Train-Test Split ===")
    trainset, testset = train_test_split(
        rec_data, 
        train_size=train_size, 
        random_state=random_state
    )
    print(f"Training set: {trainset.n_ratings} ratings")
    print(f"Test set: {len(testset)} ratings")
    
    return trainset, testset

# ============== MODEL TRAINING AND EVALUATION ==============
def train_and_evaluate(trainset, testset):
    """Train KNNBasic model and evaluate with RMSE."""
    print("\n=== TASK 7: Train KNNBasic Model ===")
    book_recommender = KNNBasic()
    book_recommender.fit(trainset)
    print("Model trained successfully")
    
    predictions = book_recommender.test(testset)
    print(f"\nFirst prediction example:")
    print(predictions[0])
    
    print("\n=== TASK 8: Evaluate with RMSE ===")
    rmse_score = rmse(predictions)
    print(f"RMSE: {rmse_score:.4f}")
    
    return book_recommender, predictions, rmse_score

# ============== PREDICTION ==============
def get_prediction(recommender, user_id, book_id):
    """Get predicted rating for a specific user-book pair."""
    print("\n=== TASK 9: User Prediction ===")
    print("User '8842281e1d1347389f2ab93d60773d4d' gave 'The Three-Body Problem' (book_id=18245960) a 5")
    
    predicted = recommender.predict(user_id, book_id)
    print(f"Predicted rating for 'The Martian' (book_id=18007564): {predicted.est:.4f}")
    
    return predicted.est

# ============== HYPERPARAMETER OPTIMIZATION ==============
def optimize_hyperparameters(trainset, testset, baseline_rmse):
    """Test different hyperparameters to reduce RMSE."""
    print("\n=== TASK 10: Hyperparameter Optimization ===")
    print(f"Baseline RMSE: {baseline_rmse:.4f}")
    
    best_rmse = baseline_rmse
    best_params = {}
    
    # Test different k values and user_based options
    k_values = [5, 10, 20, 50]
    user_based_options = [True, False]
    
    print("\nTesting hyperparameter combinations:")
    for k in k_values:
        for user_based in user_based_options:
            params = {'k': k, 'user_based': user_based}
            algo = KNNBasic(**params)
            algo.fit(trainset)
            preds = algo.test(testset)
            rmse_test = rmse(preds)
            
            improvement = baseline_rmse - rmse_test
            status = "✓ BETTER" if improvement > 0 else ""
            print(f"k={k}, user_based={user_based}: RMSE={rmse_test:.4f} ({improvement:+.4f}) {status}")
            
            if rmse_test < best_rmse:
                best_rmse = rmse_test
                best_params = params
    
    print(f"\nBest RMSE: {best_rmse:.4f}")
    print(f"Best parameters: {best_params}")
    print(f"Improvement over baseline: {baseline_rmse - best_rmse:.4f}")
    
    return best_rmse, best_params

# ============== MAIN EXECUTION ==============
if __name__ == "__main__":
    # Load and clean data
    book_ratings = load_and_clean_data('goodreads_ratings.csv')
    
    # Prepare Surprise dataset
    rec_data = prepare_surprise_dataset(book_ratings)
    
    # Split data
    trainset, testset = split_data(rec_data)
    
    # Train and evaluate
    recommender, predictions, baseline_rmse = train_and_evaluate(trainset, testset)
    
    # Get specific prediction
    get_prediction(recommender, '8842281e1d1347389f2ab93d60773d4d', '18007564')
    
    # Optimize hyperparameters
    optimize_hyperparameters(trainset, testset, baseline_rmse)
