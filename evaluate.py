"""Measures how good each method is.
We hide 20% of the ratings, ask for the top 10 recommendations, and check
how many of the movies the user really liked (but we hid) were found."""

import config
from data_loader import build_dataset
from recommenders import ItemBasedRecommender, PopularityRecommender, UserBasedRecommender


def evaluate(recommender, data, n):
    """Returns (precision@n, recall@n, hit rate), averaged over all users that have hidden liked movies."""
    precisions, recalls, hits = [], [], 0
    for user, relevant in data.test_items.items():
        recommended = {col for col, _ in recommender.recommend(user, n)}
        found = len(recommended & relevant)
        precisions.append(found / n)              # how much of the list was a hit
        recalls.append(found / len(relevant))     # how much of the liked movies we found
        hits += found > 0                         # did we find at least one?
    users = len(precisions)
    return sum(precisions) / users, sum(recalls) / users, hits / users


def main():
    print("Loading data and hiding 20% of the ratings for testing...")
    try:
        data = build_dataset(test_fraction=config.TEST_FRACTION)
    except FileNotFoundError as error:
        print(error)
        return
    n = config.TOP_N
    print(f"{len(data.user_ids)} users, {len(data.movie_ids)} movies, "
          f"{len(data.test_items)} users with hidden liked movies\n")

    methods = [PopularityRecommender(data.matrix),
               ItemBasedRecommender(data.matrix),
               UserBasedRecommender(data.matrix)]

    print(f"{'Method':<40}{'Precision@' + str(n):>13}{'Recall@' + str(n):>12}{'Hit rate':>11}")
    print("-" * 76)
    for method in methods:
        precision, recall, hit_rate = evaluate(method, data, n)
        print(f"{method.name:<40}{precision:>13.3f}{recall:>12.3f}{hit_rate:>11.3f}")


if __name__ == "__main__":
    main()