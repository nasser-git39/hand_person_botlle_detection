import os
from datetime import datetime, timezone
from pathlib import Path

from bson import ObjectId
from pymongo import MongoClient


MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
DATABASE_NAME = os.getenv("MONGODB_DB", "hand_person_detection")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION", "detections")

client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
db = client[DATABASE_NAME]
detections = db[COLLECTION_NAME]


def save_detection(source: str, image_file: str, objects: list[dict], confidence: float):
    document = {
        "source": source,
        "image_file": image_file,
        "objects": objects,
        "count": len(objects),
        "confidence_threshold": confidence,
        "timestamp": datetime.now(timezone.utc),
    }
    return detections.insert_one(document).inserted_id


def get_history(classes: list[str] | None = None, min_confidence: float = 0.0):
    pipeline = [
        {"$match": {"objects.confidence": {"$gte": min_confidence}}},
    ]
    if classes:
        pipeline.append({"$match": {"objects.class_name": {"$in": classes}}})
    pipeline.append({"$sort": {"timestamp": -1}})
    return list(detections.aggregate(pipeline))


def delete_detection(detection_id):
    if isinstance(detection_id, ObjectId):
        return detections.delete_one({"_id": detection_id})
    return detections.delete_one({"_id": ObjectId(detection_id)})


def class_stats():
    pipeline = [
        {"$unwind": "$objects"},
        {
            "$group": {
                "_id": "$objects.class_name",
                "total": {"$sum": 1},
                "avg_confidence": {"$avg": "$objects.confidence"},
            }
        },
        {"$sort": {"total": -1}},
    ]
    return list(detections.aggregate(pipeline))


def detections_per_day():
    pipeline = [
        {
            "$group": {
                "_id": {
                    "$dateToString": {
                        "format": "%Y-%m-%d",
                        "date": "$timestamp",
                        "timezone": "UTC",
                    }
                },
                "images": {"$sum": 1},
                "objects": {"$sum": "$count"},
            }
        },
        {"$sort": {"_id": 1}},
    ]
    return list(detections.aggregate(pipeline))
