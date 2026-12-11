"""Three ways to recommend movies. Each class has the same method:
recommend(user_row, n) -> list of (movie_column, score), best first."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

import config


def centre_by_user(matrix):
    """Subtract each user's own average rating from the movies they rated.
    After this, a positive number means "liked more than usual" and a negative
    number means "liked less than usual". Unrated movies stay 0."""
    rated = matrix > 0
    counts = rated.sum(axis=1)
    sums = matrix.sum(axis=1)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return np.where(rated, matrix - means[:, None], 0).astype(np.float32)


def top_n(scores, already_rated, n):
    """Pick the n best-scoring movies, skipping ones the user has already rated."""
    scores = scores.astype(float)
    scores[already_rated] = -np.inf
    best = np.argsort(scores)[::-1][:n]
    return [(int(i), float(scores[i])) for i in best if scores[i] > 0]


class PopularityRecommender:
    """Baseline: recommend the movies that the most users liked. Same list for everyone."""
    name = "Popularity (same list for everyone)"

    def __init__(self, matrix):
        self.matrix = matrix
        # for each movie, count how many users rated it at or above the "liked" level
        self.scores = (matrix >= config.LIKE_THRESHOLD).sum(axis=0)

    def recommend(self, user, n):
        return top_n(self.scores, self.matrix[user] > 0, n)

    def recommend_new_user(self, n):
        """A brand-new user has no ratings, so nothing is excluded."""
        return top_n(self.scores, np.zeros(len(self.scores), dtype=bool), n)


class ItemBasedRecommender:
    """A movie scores high if it is similar to movies the user rated above their average."""
    name = "Item-based collaborative filtering"

    def __init__(self, matrix):
        self.matrix = matrix
        self.centred = centre_by_user(matrix)
        # similarity of every movie to every other movie (adjusted cosine similarity)
        self.sim = cosine_similarity(self.centred.T)
        np.fill_diagonal(self.sim, 0)   # a movie should not count as similar to itself

    def recommend(self, user, n):
        # for each movie: add up similarity x how much the user liked each rated movie
        scores = self.centred[user] @ self.sim
        return top_n(scores, self.matrix[user] > 0, n)


class UserBasedRecommender:
    """A movie scores high if users with similar taste rated it above their average."""
    name = "User-based collaborative filtering"

    def __init__(self, matrix):
        self.matrix = matrix
        self.centred = centre_by_user(matrix)
        # similarity of every user to every other user (like a Pearson correlation)
        self.sim = cosine_similarity(self.centred)
        np.fill_diagonal(self.sim, 0)   # a user is not their own neighbour

    def recommend(self, user, n):
        sims = self.sim[user]
        neighbours = np.argsort(sims)[::-1][:config.NUM_NEIGHBOURS]   # most similar users
        # each neighbour's opinions, weighted by how similar they are to this user
        scores = sims[neighbours] @ self.centred[neighbours]
        return top_n(scores, self.matrix[user] > 0, n)