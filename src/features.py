"""Feature engineering and preprocessing helpers for Part B Stage 1.

``build_features`` is deliberately a plain function with the exact signature
required by the assignment. It is used as the first step of a scikit-learn
Pipeline through:

    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})

The training frequency dictionary therefore travels inside the saved pipeline
and is never recomputed from incoming rows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
# Import concrete implementations directly. The package-level imports also load
# unrelated compiled extensions that this environment's Application Control
# policy blocks; these direct imports expose the same scikit-learn classes.
from sklearn.compose._column_transformer import ColumnTransformer
from sklearn.impute._base import SimpleImputer
from sklearn.model_selection._split import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing._data import StandardScaler
from sklearn.preprocessing._encoders import OneHotEncoder
from sklearn.preprocessing._function_transformer import FunctionTransformer

RESTAURANTS_PATH = Path("data/restaurants.csv")

# Raw identifiers, timestamps and outcome/audit columns must not enter models.
# The raw restaurant_id is replaced by restaurant_freq below.
EXCLUDED_SOURCE_COLUMNS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "hour",
    "hour_sin",
    "hour_cos",
    "peak_hour",
    "restaurant_freq",
    "distance_rain",
    "distance_heavy_rain",
    "rating",
    "avg_prep_min",
    "price_tier",
    "promo_used",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_bin",
]

FINAL_FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(df, freq_counts):
    """Build ETA features from one orders-style DataFrame.

    Args:
        df: DataFrame containing the Part A split columns. The target column may
            be present for training; it is dropped before features are returned.
        freq_counts: Dictionary ``{restaurant_id: number_of_training_orders}``
            computed once from the training set.

    Returns:
        A DataFrame containing only model-ready engineered feature columns.
    """
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    if not restaurants["restaurant_id"].is_unique:
        raise ValueError("restaurants.csv restaurant_id must be unique.")

    # Many orders map to one restaurant row; validate guards against row multiplication.
    joined = df.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )
    if len(joined) != len(df):
        raise AssertionError("Restaurant join changed the row count.")

    features = joined.copy()

    order_time = pd.to_datetime(features["order_ts"], errors="coerce")
    if order_time.isna().any():
        raise ValueError("Every order_ts value must be parseable.")

    hour = order_time.dt.hour.astype(float)
    features["hour"] = hour
    features["peak_hour"] = hour.isin([19, 20, 21]).astype(int)
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # Unseen restaurant ids are intentionally mapped to frequency 0.
    features["restaurant_freq"] = (
        features["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    )

    rain_indicator = (features["weather"] == "rain").astype(float)
    heavy_rain_indicator = (features["weather"] == "heavy_rain").astype(float)
    features["distance_rain"] = features["distance_km"] * rain_indicator
    features["distance_heavy_rain"] = (
        features["distance_km"] * heavy_rain_indicator
    )

    # A binned distance feature can capture non-linear delivery-time effects.
    features["distance_bin"] = (
        pd.cut(
            features["distance_km"],
            bins=[-np.inf, 5, 10, 15, np.inf],
            labels=["0-5", "5-10", "10-15", "15+"],
        )
        .astype(object)
    )

    features = features.drop(columns=EXCLUDED_SOURCE_COLUMNS, errors="ignore")
    return features[FINAL_FEATURE_COLUMNS]


def make_preprocessor(for_linear=True):
    """Build the ColumnTransformer used after feature engineering.

    Linear-family models use ``drop="first"`` so one-hot blocks do not sum to
    one on top of an intercept. Tree-based models keep the full one-hot block.
    """
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if for_linear else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_feature_pipeline(freq_counts, for_linear=True):
    """Return a pipeline whose first step is the required FunctionTransformer."""
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                ),
            ),
            ("preprocess", make_preprocessor(for_linear=for_linear)),
        ]
    )


def make_eta_validation_split(train):
    """Return the single 80/20 ETA validation split used by Stage 1 tasks.

    The split is made from data/train.csv only. It is deliberately not made
    from the Part A test set, and every Stage 1 validation metric must reuse
    this exact call.
    """
    return train_test_split(train, test_size=0.2, random_state=42)
