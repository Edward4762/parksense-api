from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd
import numpy as np
import json

from catboost import CatBoostRegressor

# =====================================================
# APP
# =====================================================

app = FastAPI(
    title="ParkSense API",
    version="1.0"
)

# =====================================================
# LOAD FILES ON STARTUP
# =====================================================

print("Loading files...")

model = CatBoostRegressor()
model.load_model("count_predictor.cbm")

metadata_df = pd.read_csv(
    "cluster_metadata.csv"
)

latest_df = pd.read_csv(
    "latest_state.csv"
)

with open(
    "feature_importance.json",
    "r"
) as f:
    feature_importance = json.load(f)

with open(
    "repeat_offenders.json",
    "r"
) as f:
    repeat_offenders = json.load(f)

print("Loaded successfully.")

# =====================================================
# FEATURES
# =====================================================

FEATURES = [
    "location_cluster",
    "violation_type_encoded",

    "hour",
    "weekday",
    "month",

    "is_weekend",

    "hour_sin",
    "hour_cos",

    "lag_1",
    "lag_2",
    "lag_3",

    "lag_24",
    "lag_48",

    "lag_168",
    "lag_336",

    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_mean_24",
    "rolling_mean_72",

    "rolling_mean_168",
    "rolling_mean_336",

    "avg_hour_count",
    "avg_hour_weekday_count"
]

# =====================================================
# REQUEST MODEL
# =====================================================

class PredictRequest(BaseModel):
    timestamp: str

# =====================================================
# ROOT
# =====================================================

@app.get("/")
def root():
    return {
        "status": "success",
        "message": "ParkSense API Running"
    }

# =====================================================
# FEATURE IMPORTANCE
# =====================================================

@app.get("/feature_importance")
def get_feature_importance():
    return feature_importance

# =====================================================
# REPEAT OFFENDERS
# =====================================================

@app.get("/repeat_offenders")
def get_repeat_offenders():
    return repeat_offenders

# =====================================================
# PREDICT
# =====================================================

@app.post("/predict")
def predict(req: PredictRequest):

    ts = pd.Timestamp(req.timestamp)

    hour = ts.hour
    weekday = ts.weekday()
    month = ts.month

    working_df = latest_df.copy()

    working_df["hour"] = hour
    working_df["weekday"] = weekday
    working_df["month"] = month

    working_df["is_weekend"] = int(
        weekday >= 5
    )

    working_df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    working_df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    pred_log = model.predict(
        working_df[FEATURES]
    )

    preds = np.expm1(pred_log)
    preds = np.maximum(preds, 0)

    working_df["predicted_count"] = (
        preds.round().astype(int)
    )

    cluster_response = []

    city_total = 0

    for cluster_id in sorted(
        working_df["location_cluster"].unique()
    ):

        cluster_rows = working_df[
            working_df["location_cluster"]
            == cluster_id
        ]

        meta = metadata_df[
            metadata_df["cluster_id"]
            == cluster_id
        ].iloc[0]

        predictions = {}

        total_cluster = 0

        for _, row in cluster_rows.iterrows():

            violation_type = row["violation_type"]

            count = int(
                row["predicted_count"]
            )

            predictions[
                violation_type
            ] = count

            total_cluster += count

        city_total += total_cluster

        risk_score = min(
            1.0,
            (
                0.5 * (total_cluster / 20)
                +
                0.3 * float(
                    meta[
                        "historical_severe_ratio"
                    ]
                )
                +
                0.2 * float(
                    meta[
                        "historical_repeat_ratio"
                    ]
                )
            )
        )

        cluster_response.append(
            {
                "cluster_id":
                    int(cluster_id),

                "area_name":
                    meta["area_name"],

                "latitude":
                    float(
                        meta["latitude"]
                    ),

                "longitude":
                    float(
                        meta["longitude"]
                    ),

                "h3_cell":
                    meta["h3_cell"],

                "historical_peak_hour":
                    int(
                        meta[
                            "historical_peak_hour"
                        ]
                    ),

                "historical_severe_ratio":
                    round(
                        float(
                            meta[
                                "historical_severe_ratio"
                            ]
                        ),
                        3
                    ),

                "historical_repeat_ratio":
                    round(
                        float(
                            meta[
                                "historical_repeat_ratio"
                            ]
                        ),
                        3
                    ),

                "predictions":
                    predictions,

                "total_predicted_violations":
                    total_cluster,

                "risk_score":
                    round(
                        risk_score,
                        3
                    )
            }
        )

    city_stats = {
        "total_violations":
            int(city_total),

        "total_clusters":
            len(cluster_response),

        "avg_violations":
            round(
                city_total
                /
                len(cluster_response),
                2
            )
    }

    return {
        "status": "success",
        "timestamp": req.timestamp,
        "clusters": cluster_response,
        "city_stats": city_stats
    }