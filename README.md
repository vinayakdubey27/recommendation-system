# Movie Recommendation System

A recommender that suggests movies to a user based on their ratings and on the ratings of similar users. It uses the MovieLens small dataset (about 100,000 ratings from 610 users on about 9,700 movies) and compares three methods.

## Features

- **Item-based collaborative filtering:** recommends movies similar to the ones the user rated above their own average
- **User-based collaborative filtering:** recommends movies that users with similar taste rated highly
- **Popularity baseline:** the movies liked by the most users, used as a fallback and as a comparison
- Ranked top-10 list with titles and genres for any user ID
- Handles new users (no history) with the popularity list
- An evaluation script that hides 20% of the ratings and measures Precision@10, Recall@10 and hit rate
- Handles bad input (letters, unknown user ID, wrong menu choice)

## Project structure

| File | What it does |
|---|---|
| `config.py` | Settings and file paths in one place |
| `data_loader.py` | Reads the CSV files and builds the user x movie rating matrix |
| `recommenders.py` | The three recommendation methods |
| `evaluate.py` | Compares the methods on hidden ratings |
| `recommend.py` | The terminal app: enter a user ID and get recommendations |

## How to run

Tested with Python 3.13 on Windows.

1. Install the libraries:

```
pip install -r requirements.txt
```

2. Download **ml-latest-small.zip** from https://grouplens.org/datasets/movielens/latest/ and extract it so that you have `data/ml-latest-small/ratings.csv` and `data/ml-latest-small/movies.csv`. The dataset is not included in this repository.

3. Run the app:

```
python recommend.py
```

Type a user ID (1 to 610), choose a method, and see the top 10 movies. Type `new` for a new-user list or `q` to quit.

4. Compare the methods:

```
python evaluate.py
```

## How it works

1. **Rating matrix.** Every user is a row and every movie is a column. Each cell holds the rating, or 0 if the user did not rate that movie. Movies with fewer than 5 ratings are removed because their similarities would be unreliable.
2. **Centring.** Users rate on different scales, so I subtract each user's own average from their ratings. A positive number now means "liked more than usual".
3. **Item-based.** I compute the cosine similarity between every pair of movies on the centred ratings (adjusted cosine). A movie scores high if it is similar to movies the user liked. Movies already rated are excluded.
4. **User-based.** I compute the cosine similarity between users on the centred ratings. For one user, I take the 30 most similar users and score each movie by their opinions, weighted by how similar they are.
5. **Popularity.** Count how many users rated each movie 4.0 or higher.
6. **Evaluation.** 20% of all ratings are hidden at random. For each user, I ask for the top 10 movies and check how many of the hidden movies the user rated 4.0 or higher were found.
   - Precision@10: the share of the 10 recommendations that were hits
   - Recall@10: the share of the user's hidden liked movies that were found
   - Hit rate: the share of users with at least one hit

## Results

PASTE THE OUTPUT OF evaluate.py HERE

## Limitations and future improvements

Limitations:

- It uses only ratings. Genres, tags, search queries and timestamps are not used.
- A new user gets the same popularity list as everyone else.
- The scores favour popular movies, because popular movies have more similar neighbours.
- The train/test split is random, not by time, so it is not a perfect picture of real use.
- The rating matrix is stored in full, so this would not scale to millions of users.
- I did not tune settings such as the number of neighbours, and I did not measure rating-prediction error (RMSE).

Future improvements:

- Matrix factorization (such as SVD) to learn hidden taste factors
- A hybrid that also uses genres, which would help new users and new movies
- Split the data by time and tune the settings
- Use a sparse matrix to handle larger datasets
- A simple web interface