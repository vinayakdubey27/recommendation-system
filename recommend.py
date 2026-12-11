"""The app: type a user ID and get a ranked list of recommended movies."""

import numpy as np

import config
from data_loader import build_dataset
from recommenders import ItemBasedRecommender, PopularityRecommender, UserBasedRecommender


def ask_user(data):
    """Keep asking until the input is valid.
    Returns a row number, the word 'new', or None if the user wants to quit."""
    first, last = int(data.user_ids[0]), int(data.user_ids[-1])
    while True:
        text = input(f"\nUser ID ({first}-{last}), 'new' for a new user, or q to quit: ").strip().lower()
        if text in ("q", "quit", "exit"):
            return None
        if text == "new":
            return "new"
        if not text.isdecimal():
            print("Please type a number, 'new', or q.")
            continue
        user_id = int(text)
        if user_id not in data.user_index:
            print(f"No user with ID {user_id}. Valid IDs are {first} to {last}.")
            continue
        return data.user_index[user_id]


def ask_method(methods):
    """Let the user pick which recommender to use."""
    print("\nChoose a method:")
    for key, recommender in methods.items():
        print(f"  {key}. {recommender.name}")
    while True:
        choice = input("Method number (press Enter for 1): ").strip() or "1"
        if choice in methods:
            return methods[choice]
        print("Please type 1, 2 or 3.")


def show_taste(data, user, count=5):
    """Show the movies this user rated highest, so we can see if the recommendations make sense."""
    ratings = data.matrix[user]
    top = np.argsort(ratings)[::-1][:count]
    print(f"\nMovies user {data.user_ids[user]} rated highest:")
    for col in top:
        if ratings[col] > 0:
            print(f"  {ratings[col]:.1f}  {data.title(col)}")


def show_recommendations(data, recs, heading):
    print(f"\n{heading}")
    for rank, (col, _) in enumerate(recs, start=1):
        print(f"{rank:>2}. {data.title(col)}  [{data.genres(col)}]")


def main():
    print("Loading MovieLens and building the models (takes a few seconds)...")
    try:
        data = build_dataset(test_fraction=0.0)   # use every rating
    except FileNotFoundError as error:
        print(error)
        return

    popularity = PopularityRecommender(data.matrix)
    methods = {"1": ItemBasedRecommender(data.matrix),
               "2": UserBasedRecommender(data.matrix),
               "3": popularity}
    print(f"Ready: {len(data.user_ids)} users and {len(data.movie_ids)} movies.")

    while True:
        user = ask_user(data)
        if user is None:
            print("Goodbye!")
            break

        if user == "new":
            recs = popularity.recommend_new_user(config.TOP_N)
            show_recommendations(data, recs, "A new user has no ratings yet, so we show the most-liked movies overall:")
            continue

        recommender = ask_method(methods)
        show_taste(data, user)
        recs = recommender.recommend(user, config.TOP_N)
        heading = f"Top {config.TOP_N} for user {data.user_ids[user]} ({recommender.name}):"
        if not recs:
            print("\nThis method has too little signal for this user, so we use popular movies instead.")
            recs = popularity.recommend(user, config.TOP_N)
            heading = f"Top {config.TOP_N} popular movies this user has not rated:"
        show_recommendations(data, recs, heading)


if __name__ == "__main__":
    main()