"""Loads MovieLens, cleans it, and builds the user x movie rating matrix."""

import numpy as np
import pandas as pd

import config


class Dataset:
    """Holds everything the recommenders need."""

    def __init__(self, matrix, user_ids, movie_ids, movies, test_items):
        self.matrix = matrix          # rows = users, columns = movies, 0 means "not rated"
        self.user_ids = user_ids      # row number -> real userId
        self.movie_ids = movie_ids    # column number -> real movieId
        self.movies = movies          # table with title and genres, indexed by movieId
        self.test_items = test_items  # row number -> set of liked movies hidden from training
        self.user_index = {int(uid): row for row, uid in enumerate(user_ids)}

    def title(self, col):
        return self.movies.loc[self.movie_ids[col], "title"]

    def genres(self, col):
        return self.movies.loc[self.movie_ids[col], "genres"].replace("|", ", ")


def load_raw():
    """Read the two CSV files. Gives a clear message if they are missing."""
    for path in (config.RATINGS_FILE, config.MOVIES_FILE):
        if not path.exists():
            raise FileNotFoundError(
                f"Could not find {path}\n"
                "Download ml-latest-small from grouplens.org and extract it into data/")
    ratings = pd.read_csv(config.RATINGS_FILE, usecols=["userId", "movieId", "rating"])
    movies = pd.read_csv(config.MOVIES_FILE).set_index("movieId")
    return ratings, movies


def build_dataset(test_fraction=0.0):
    """Build the rating matrix.
    test_fraction = 0.0 uses every rating (for the app).
    test_fraction = 0.2 hides 20% of the ratings so evaluate.py can test on them."""
    ratings, movies = load_raw()

    # 1. Drop movies with very few ratings: their similarities would be unreliable
    counts = ratings["movieId"].value_counts()
    popular_enough = counts[counts >= config.MIN_MOVIE_RATINGS].index
    ratings = ratings[ratings["movieId"].isin(popular_enough)]

    # 2. Randomly hide some ratings for testing (repeatable because of the seed)
    rng = np.random.default_rng(config.SEED)
    is_test = rng.random(len(ratings)) < test_fraction
    train = ratings[~is_test]
    test = ratings[is_test]

    # 3. Give every user and movie a row/column number
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = np.sort(ratings["movieId"].unique())
    user_pos = {int(u): i for i, u in enumerate(user_ids)}
    movie_pos = {int(m): i for i, m in enumerate(movie_ids)}

    # 4. Fill the matrix with the training ratings
    matrix = np.zeros((len(user_ids), len(movie_ids)), dtype=np.float32)
    rows = train["userId"].map(user_pos).to_numpy()
    cols = train["movieId"].map(movie_pos).to_numpy()
    matrix[rows, cols] = train["rating"].to_numpy()

    # 5. Remember which movies each user liked among the hidden ratings
    test_items = {}
    liked = test[test["rating"] >= config.LIKE_THRESHOLD]
    for user_id, movie_id in zip(liked["userId"], liked["movieId"]):
        test_items.setdefault(user_pos[int(user_id)], set()).add(movie_pos[int(movie_id)])

    return Dataset(matrix, user_ids, movie_ids, movies, test_items)