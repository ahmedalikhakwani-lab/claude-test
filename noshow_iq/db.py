"""MongoDB access layer.

Reads MONGO_URI from the environment — never hardcode credentials.
When MONGO_URI is unset (e.g. local pytest), we fall back to mongomock so
tests run offline.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

PREDICTIONS = "predictions"
TRAINING_RUNS = "training_runs"


def _build_client():
    uri = os.environ.get("MONGO_URI")
    if uri:
        from pymongo import MongoClient
        return MongoClient(uri, serverSelectionTimeoutMS=3000)
    try:
        import mongomock
        return mongomock.MongoClient()
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "MONGO_URI is not set and mongomock is not installed. "
            "Set MONGO_URI or `pip install mongomock`."
        ) from e


class Database:
    """Lazy-initialised Mongo wrapper used by the FastAPI app."""

    def __init__(self, db_name: Optional[str] = None) -> None:
        self.db_name = db_name or os.environ.get("MONGO_DB", "noshow_iq")
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = _build_client()
        return self._client

    @property
    def db(self):
        return self.client[self.db_name]

    def log_prediction(self, document: Dict[str, Any]) -> str:
        result = self.db[PREDICTIONS].insert_one(document)
        return str(result.inserted_id)

    def log_training_run(self, document: Dict[str, Any]) -> str:
        result = self.db[TRAINING_RUNS].insert_one(document)
        return str(result.inserted_id)

    def recent_predictions(self, limit: int = 20) -> List[Dict[str, Any]]:
        cursor = (
            self.db[PREDICTIONS]
            .find({}, {"_id": 0})
            .sort("timestamp", -1)
            .limit(limit)
        )
        return list(cursor)

    def stats(self) -> Dict[str, Any]:
        """All numbers come from a Mongo aggregation pipeline — no Python math."""
        pipeline = [
            {
                "$facet": {
                    "totals": [
                        {
                            "$group": {
                                "_id": None,
                                "total_predictions": {"$sum": 1},
                                "high_risk_count": {
                                    "$sum": {
                                        "$cond": [
                                            {"$eq": ["$risk_level", "HIGH"]}, 1, 0,
                                        ]
                                    }
                                },
                                "medium_risk_count": {
                                    "$sum": {
                                        "$cond": [
                                            {"$eq": ["$risk_level", "MEDIUM"]}, 1, 0,
                                        ]
                                    }
                                },
                                "low_risk_count": {
                                    "$sum": {
                                        "$cond": [
                                            {"$eq": ["$risk_level", "LOW"]}, 1, 0,
                                        ]
                                    }
                                },
                                "average_probability": {"$avg": "$probability"},
                            }
                        }
                    ],
                    "last_training": [
                        {"$sort": {"timestamp": -1}},
                        {"$limit": 1},
                        {"$project": {"_id": 0, "timestamp": 1}},
                    ],
                }
            },
        ]

        agg = list(self.db[PREDICTIONS].aggregate(pipeline))
        last_training = list(
            self.db[TRAINING_RUNS]
            .find({}, {"_id": 0, "timestamp": 1})
            .sort("timestamp", -1)
            .limit(1)
        )

        totals = agg[0]["totals"][0] if agg and agg[0]["totals"] else {
            "total_predictions": 0,
            "high_risk_count": 0,
            "medium_risk_count": 0,
            "low_risk_count": 0,
            "average_probability": None,
        }
        totals.pop("_id", None)
        totals["last_trained"] = (
            last_training[0]["timestamp"].isoformat()
            if last_training and last_training[0].get("timestamp") is not None
            else None
        )
        return totals
