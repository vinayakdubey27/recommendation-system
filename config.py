"""Settings for the recommendation system.
Everything you might want to change lives here."""

from pathlib import Path

# ---------- Paths ----------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "ml-latest-small"
RATINGS_FILE = DATA_DIR / "ratings.csv"
MOVIES_FILE = DATA_DIR / "movies.csv"

# ---------- Data ----------
MIN_MOVIE_RATINGS = 5     # movies with fewer ratings are dropped (too little data to judge)
LIKE_THRESHOLD = 4.0      # a rating of 4.0 or more means "the user liked it"

# ---------- Recommenders ----------
NUM_NEIGHBOURS = 30       # user-based: how many similar users we listen to
TOP_N = 10                # how many movies to recommend

# ---------- Evaluation ----------
TEST_FRACTION = 0.2       # hide 20% of the ratings and try to predict them
SEED = 42                 # makes the random split repeatable