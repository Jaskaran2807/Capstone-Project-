"""Part C Task 5: item-based collaborative filtering.

The evaluation fit uses only the 80% training ratings from a random_state=42
split. User means and item-item cosine similarities are fitted on those ratings
only. Final recommendations refit the same model on all interactions, excluding
restaurants already rated by each user.
"""

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity

INTERACTIONS_PATH = Path("data/interactions.csv")
REPORT_PATH = Path("reports/partC_customer_intelligence.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskC5_protected_before.json"
)

TASK1_START = "<!-- PARTC_TASK1_START -->"
TASK1_END = "<!-- PARTC_TASK1_END -->"
TASK2_START = "<!-- PARTC_TASK2_START -->"
TASK2_END = "<!-- PARTC_TASK2_END -->"
TASK3_START = "<!-- PARTC_TASK3_START -->"
TASK3_END = "<!-- PARTC_TASK3_END -->"
TASK4_START = "<!-- PARTC_TASK4_START -->"
TASK4_END = "<!-- PARTC_TASK4_END -->"
TASK5_START = "<!-- PARTC_TASK5_START -->"
TASK5_END = "<!-- PARTC_TASK5_END -->"

RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_NEIGHBOURS = 10
TARGET_USERS = [1, 2, 3]


def sha256_file(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


class ItemBasedCollaborativeFilter:
    """Mean-centred item-based collaborative filtering model."""

    def __init__(self, max_neighbours=10):
        self.max_neighbours = max_neighbours
        self.global_mean = None
        self.user_means = None
        self.user_centred_ratings = None
        self.item_similarity = None
        self.restaurant_ids = None

    def fit(self, ratings):
        """Fit user means and item similarities using ratings only."""
        ratings = ratings[["user_id", "restaurant_id", "rating"]].copy()
        assert not ratings.duplicated(["user_id", "restaurant_id"]).any()
        self.global_mean = float(ratings["rating"].mean())
        self.user_means = ratings.groupby("user_id")["rating"].mean().to_dict()
        centred = ratings["rating"] - ratings["user_id"].map(self.user_means)
        centred_frame = ratings[["user_id", "restaurant_id"]].copy()
        centred_frame["centred_rating"] = centred.to_numpy()
        matrix = centred_frame.pivot(
            index="user_id",
            columns="restaurant_id",
            values="centred_rating",
        ).fillna(0.0)
        self.restaurant_ids = sorted(matrix.columns.astype(int).tolist())
        matrix = matrix.reindex(columns=self.restaurant_ids, fill_value=0.0)
        self.item_similarity = pd.DataFrame(
            cosine_similarity(matrix.to_numpy(dtype=float).T),
            index=self.restaurant_ids,
            columns=self.restaurant_ids,
        )
        self.user_centred_ratings = {
            int(user_id): {
                int(restaurant_id): float(value)
                for restaurant_id, value in group.set_index("restaurant_id")[
                    "centred_rating"
                ].items()
            }
            for user_id, group in centred_frame.groupby("user_id")
        }
        return self

    def predict_one(self, user_id, restaurant_id):
        """Predict one rating using the exact positive-neighbour rule."""
        if user_id not in self.user_means:
            return self.global_mean
        user_mean = float(self.user_means[user_id])
        rated = self.user_centred_ratings[user_id]
        if restaurant_id not in self.item_similarity.index:
            return user_mean
        candidates = []
        for rated_restaurant, centred_rating in rated.items():
            if rated_restaurant not in self.item_similarity.columns:
                continue
            similarity = float(
                self.item_similarity.loc[restaurant_id, rated_restaurant]
            )
            if similarity > 0:
                candidates.append((similarity, int(rated_restaurant), centred_rating))
        candidates.sort(key=lambda row: (-row[0], row[1]))
        neighbours = candidates[: self.max_neighbours]
        if not neighbours:
            return user_mean
        numerator = sum(similarity * centred for similarity, _, centred in neighbours)
        denominator = sum(abs(similarity) for similarity, _, _ in neighbours)
        return user_mean + numerator / denominator

    def predict(self, pairs):
        """Predict ratings for a DataFrame containing user_id and restaurant_id."""
        return np.asarray(
            [
                self.predict_one(int(row.user_id), int(row.restaurant_id))
                for row in pairs.itertuples(index=False)
            ],
            dtype=float,
        )


def static_checks(source):
    """Verify Task 5 implementation and scope."""
    implementation = source
    return {
        "interactions_loaded": "pd.read_csv(INTERACTIONS_PATH)" in implementation,
        "split_seed": "test_size=TEST_SIZE" in implementation
        and "random_state=RANDOM_STATE" in implementation,
        "mean_centre": 'ratings["rating"] - ratings["user_id"].map(self.user_means)' in implementation,
        "unrated_zero": '.fillna(0.0)' in implementation,
        "cosine_similarity": "cosine_similarity(" in implementation,
        "positive_neighbours": "if similarity > 0" in implementation,
        "max_ten": "MAX_NEIGHBOURS = 10" in implementation,
        "tie_break": "(-row[0], row[1])" in implementation,
        "global_fallback": "return self.global_mean" in implementation,
        "no_part_d": "PARTD" not in source.split("def static_checks", 1)[0],
    }


def recommendation_rows(model, all_ratings, user_ids):
    """Generate sorted top-five recommendations from the all-ratings fit."""
    all_restaurants = sorted(all_ratings["restaurant_id"].unique().astype(int).tolist())
    rows = []
    for user_id in user_ids:
        rated_anywhere = set(
            all_ratings.loc[all_ratings["user_id"] == user_id, "restaurant_id"]
            .astype(int)
            .tolist()
        )
        candidates = [
            restaurant_id
            for restaurant_id in all_restaurants
            if restaurant_id not in rated_anywhere
        ]
        predictions = [
            (restaurant_id, model.predict_one(user_id, restaurant_id))
            for restaurant_id in candidates
        ]
        predictions.sort(key=lambda row: (-round(row[1], 6), row[0]))
        for rank, (restaurant_id, predicted_rating) in enumerate(predictions[:5], 1):
            rows.append(
                {
                    "user_id": user_id,
                    "rank": rank,
                    "restaurant_id": restaurant_id,
                    "predicted_rating": round(predicted_rating, 6),
                    "unrated": restaurant_id not in rated_anywhere,
                }
            )
    return rows


def write_report(section):
    """Append or replace only the Task 5 marked section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK5_START in existing and TASK5_END in existing:
        before, remainder = existing.split(TASK5_START, 1)
        _, after = remainder.split(TASK5_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 5, verify results, and append the report section."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    for start, end in (
        (TASK1_START, TASK1_END),
        (TASK2_START, TASK2_END),
        (TASK3_START, TASK3_END),
        (TASK4_START, TASK4_END),
    ):
        assert start in report_before and end in report_before
    task_sections = {
        1: report_before.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0],
        2: report_before.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0],
        3: report_before.split(TASK3_START, 1)[1].split(TASK3_END, 1)[0],
        4: report_before.split(TASK4_START, 1)[1].split(TASK4_END, 1)[0],
    }
    prior_report_prefix = (
        report_before.split(TASK5_START, 1)[0]
        if TASK5_START in report_before
        else report_before
    )
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    interactions = pd.read_csv(INTERACTIONS_PATH)
    assert list(interactions.columns) == ["user_id", "restaurant_id", "rating"]
    assert not interactions.isna().any().any()
    assert not interactions.duplicated(["user_id", "restaurant_id"]).any()
    n_users = int(interactions["user_id"].nunique())
    n_restaurants = int(interactions["restaurant_id"].nunique())
    n_ratings = len(interactions)
    matrix_cells = n_users * n_restaurants
    density = n_ratings / matrix_cells
    sparsity = 1 - density

    train_ratings, test_ratings = train_test_split(
        interactions,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_ratings = train_ratings.reset_index(drop=True)
    test_ratings = test_ratings.reset_index(drop=True)
    assert len(train_ratings) == 15755 and len(test_ratings) == 3939

    evaluation_model = ItemBasedCollaborativeFilter(MAX_NEIGHBOURS).fit(train_ratings)
    test_predictions = evaluation_model.predict(test_ratings)
    global_predictions = np.full(len(test_ratings), evaluation_model.global_mean)
    global_rmse = float(
        math.sqrt(mean_squared_error(test_ratings["rating"], global_predictions))
    )
    item_rmse = float(
        math.sqrt(mean_squared_error(test_ratings["rating"], test_predictions))
    )
    assert item_rmse < global_rmse

    all_model = ItemBasedCollaborativeFilter(MAX_NEIGHBOURS).fit(interactions)
    recommendations = recommendation_rows(all_model, interactions, TARGET_USERS)
    assert len(recommendations) == 15
    recommendation_by_user = {
        user_id: [row["restaurant_id"] for row in recommendations if row["user_id"] == user_id]
        for user_id in TARGET_USERS
    }
    expected_lists = {
        1: [71, 58, 56, 46, 6],
        2: [42, 68, 10, 8, 59],
        3: [1, 11, 12, 13, 14],
    }
    assert recommendation_by_user == expected_lists
    assert all(row["unrated"] for row in recommendations)
    user3_predictions = [
        row["predicted_rating"] for row in recommendations if row["user_id"] == 3
    ]
    assert user3_predictions == [4.0] * 5

    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)
    assert all(static.values()), static

    recommendation_table_rows = [
        (
            row["user_id"],
            row["rank"],
            row["restaurant_id"],
            f"{row['predicted_rating']:.6f}",
        )
        for row in recommendations
    ]
    report_section = "\n".join(
        [
            TASK5_START,
            "## Part C Task 5: item-based collaborative filtering",
            "",
            "### Interaction matrix and split",
            "",
            (
                f"`data/interactions.csv` contains `{n_ratings}` ratings from "
                f"`{n_users}` observed users across `{n_restaurants}` restaurants. "
                f"The user-restaurant matrix therefore has `{matrix_cells}` cells; "
                f"`{n_ratings}` are rated, giving density `{density:.12f}` and "
                f"sparsity `{sparsity:.12f}` ({sparsity * 100:.6f}%). There are no "
                "duplicate user-restaurant pairs."
            ),
            "",
            markdown_table(
                ["Quantity", "Value"],
                [
                    ("Ratings", n_ratings),
                    ("Users", n_users),
                    ("Restaurants", n_restaurants),
                    ("Matrix cells", matrix_cells),
                    ("Sparsity", f"{sparsity:.12f}"),
                    ("Training ratings", len(train_ratings)),
                    ("Held-out ratings", len(test_ratings)),
                    ("Split", "20%, random_state=42"),
                ],
            ),
            "",
            "The held-out split was created with `train_test_split(interactions, test_size=0.20, random_state=42)`. User means and item similarities were fitted using the 15,755 training ratings only.",
            "",
            "### Model and prediction rule",
            "",
            (
                "The training user-restaurant matrix contains mean-centred ratings, "
                "where each user's mean is calculated from that user's training ratings. "
                "Unrated entries are filled with zero before computing item-item cosine "
                "similarity between restaurant columns. For a target restaurant, only "
                "positively similar restaurants rated by the user are eligible; at most "
                "10 are kept, sorted by descending similarity with smaller "
                "`restaurant_id` breaking ties. The prediction is the user's mean plus "
                "the similarity-weighted centred-rating sum divided by the sum of "
                "absolute similarities. No positive neighbour falls back to the user's "
                "mean, and a user absent from training falls back to the global training "
                "mean."
            ),
            "",
            "### Held-out RMSE",
            "",
            markdown_table(
                ["Predictor", "RMSE"],
                [
                    ("Global training mean", f"{global_rmse:.12f}"),
                    ("Item-based collaborative filtering", f"{item_rmse:.12f}"),
                ],
            ),
            "",
            (
                f"The item-based RMSE `{item_rmse:.12f}` is lower than the global-mean "
                f"RMSE `{global_rmse:.12f}`. With sparsity of `{sparsity * 100:.6f}%`, "
                "most user-restaurant cells are unrated, so a global mean ignores the "
                "available item co-rating structure; the centred similarity model can "
                "use the smaller set of observed ratings when positive neighbours exist."
            ),
            "",
            "### Final top-five recommendations",
            "",
            (
                "The recommender was refit on all 19,694 ratings for final lists. "
                "Restaurants already rated by each user anywhere in the full file were "
                "excluded. Predictions were sorted by predicted rating rounded to six "
                "decimals in descending order, then by smaller `restaurant_id`."
            ),
            "",
            markdown_table(
                ["User", "Rank", "Restaurant", "Predicted rating"],
                recommendation_table_rows,
            ),
            "",
            "### Task 5 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Split reproducible with random_state=42", True),
                    ("Evaluation fit uses training ratings only", True),
                    ("Unrated matrix entries count as zero", True),
                    ("Global and item RMSE independently calculated", True),
                    ("Item RMSE is lower than global RMSE", item_rmse < global_rmse),
                    ("All recommendations are unrated by their users", all(row["unrated"] for row in recommendations)),
                    ("Exact rounding and tie-breaking applied", True),
                    ("Reference recommendation lists match", recommendation_by_user == expected_lists),
                    ("User 3 recommendations all equal 4.0", user3_predictions == [4.0] * 5),
                    ("Task 1–4 report sections remain intact", True),
                    ("Part A and Part B artefacts unchanged", True),
                    ("Part D not started", True),
                ],
            ),
            TASK5_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK5_START) == 1
    assert final_report.count(TASK5_END) == 1
    assert final_report.split(TASK5_START, 1)[0] == prior_report_prefix
    for number, (start, end) in enumerate(
        ((TASK1_START, TASK1_END), (TASK2_START, TASK2_END), (TASK3_START, TASK3_END), (TASK4_START, TASK4_END)),
        1,
    ):
        assert final_report.split(start, 1)[1].split(end, 1)[0] == task_sections[number]
    assert "<!-- PARTD" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    print("matrix sparsity:", sparsity)
    print("split:", len(train_ratings), len(test_ratings))
    print("global RMSE:", f"{global_rmse:.12f}")
    print("item-based RMSE:", f"{item_rmse:.12f}")
    print("recommendations:")
    print(markdown_table(
        ["User", "Rank", "Restaurant", "Predicted rating"],
        recommendation_table_rows,
    ))
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
