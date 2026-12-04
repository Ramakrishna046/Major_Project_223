
import cv2
import json
from pathlib import Path

from core.detector import WasteDetector
from core.classifier import WasteClassifier
from core.tracker import WasteTracker
from core.config import OUTPUT_DIR


# Run classifier once every 5 frames for each confirmed object.
CLASSIFICATION_INTERVAL = 5


class WasteProcessingPipeline:

    def __init__(self):
        self.detector = WasteDetector()
        self.classifier = WasteClassifier()
        self.tracker = WasteTracker()

    def process_video(self, video_path, progress_callback=None, output_dir=None):

        video_path = Path(video_path)

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        run_dir = Path(output_dir) if output_dir else OUTPUT_DIR
        run_dir.mkdir(parents=True, exist_ok=True)

        output_path = run_dir / f"{video_path.stem}_annotated.mp4"
        frame_review_path = run_dir / "frame_review.json"

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise ValueError("Unable to open input video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        fps = fps if fps > 0 else 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Unable to create annotated video.")

        # Track-level accumulated classification probabilities.
        track_predictions = {}

        frame_records = []
        frame_number = 0

        try:
            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                frame_number += 1

                detections = self.detector.detect(frame)
                tracked_objects = self.tracker.update(detections)

                tracked_by_id = {
                    int(obj["track_id"]): obj
                    for obj in tracked_objects
                    if obj.get("track_id") is not None
                }

                frame_detections = []

                for detection in detections:

                    x1, y1, x2, y2 = detection["bbox"]

                    x1 = max(0, min(width, int(x1)))
                    y1 = max(0, min(height, int(y1)))
                    x2 = max(0, min(width, int(x2)))
                    y2 = max(0, min(height, int(y2)))

                    track_id = detection.get("track_id")

                    if track_id is not None:
                        track_id = int(track_id)

                    track_info = (
                        tracked_by_id.get(track_id)
                        if track_id is not None
                        else None
                    )

                    is_confirmed = (
                        track_info is not None
                        and track_info.get("confirmed", False)
                    )

                    classification = None

                    if track_id is not None and is_confirmed and x2 > x1 and y2 > y1:

                        if track_id not in track_predictions:

                            track_predictions[track_id] = {
                                "probability_sums": {
                                    name: 0.0
                                    for name in self.classifier.class_names
                                },
                                "sample_count": 0,
                                "last_classified_frame": 0,
                            }

                        track_data = track_predictions[track_id]

                        should_classify = (
                            track_data["sample_count"] == 0
                            or frame_number - track_data["last_classified_frame"]
                            >= CLASSIFICATION_INTERVAL
                        )

                        if should_classify:

                            crop = frame[y1:y2, x1:x2]

                            if crop.size > 0:

                                prediction = self.classifier.classify(crop)

                                for category, probability in prediction[
                                    "probabilities"
                                ].items():

                                    track_data["probability_sums"][category] += (
                                        probability
                                    )

                                track_data["sample_count"] += 1
                                track_data["last_classified_frame"] = frame_number

                        # Calculate average probabilities across sampled frames.
                        if track_data["sample_count"] > 0:

                            count = track_data["sample_count"]

                            average_probabilities = {
                                category: total / count
                                for category, total in track_data[
                                    "probability_sums"
                                ].items()
                            }

                            category = max(
                                average_probabilities,
                                key=average_probabilities.get,
                            )

                            confidence = round(
                                average_probabilities[category],
                                2,
                            )

                            classification = {
                                "category": category,
                                "confidence": confidence,
                                "recyclability": (
                                    self.classifier.recyclability_mapping.get(
                                        category,
                                        "Unknown",
                                    )
                                ),
                                "probabilities": {
                                    key: round(value, 2)
                                    for key, value in average_probabilities.items()
                                },
                                "samples": count,
                            }

                    category = (
                        classification["category"]
                        if classification
                        else "Pending"
                    )

                    class_confidence = (
                        classification["confidence"]
                        if classification
                        else None
                    )

                    recyclability = (
                        classification["recyclability"]
                        if classification
                        else "Unknown"
                    )

                    label_id = (
                        f"ID {track_id}"
                        if track_id is not None
                        else "Untracked"
                    )

                    label = f"{label_id}: {category}"

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2,
                    )

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2,
                    )

                    frame_detections.append({

                        "track_id": track_id,

                        "yolo_class": detection.get("class_name"),

                        "detection_confidence_percent": round(
                            detection["confidence"] * 100,
                            2,
                        ),

                        "bbox_x1": x1,
                        "bbox_y1": y1,
                        "bbox_x2": x2,
                        "bbox_y2": y2,

                        "efficientnet_category": category,

                        "classification_confidence_percent": class_confidence,

                        "recyclability": recyclability,

                        "classification_samples": (
                            classification["samples"]
                            if classification
                            else 0
                        ),
                    })

                cv2.putText(
                    frame,
                    f"Unique Tracked Objects: {self.tracker.get_total_count()}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

                writer.write(frame)

                frame_records.append({
                    "frame_number": frame_number,
                    "timestamp_seconds": round(
                        (frame_number - 1) / fps,
                        3,
                    ),
                    "detections": frame_detections,
                })

                if progress_callback and total_frames > 0:
                    progress_callback(
                        min(frame_number / total_frames, 1.0)
                    )

        finally:
            cap.release()
            writer.release()

        # Generate final object-level predictions.
        object_records = []

        for track_id, track_data in track_predictions.items():

            count = track_data["sample_count"]

            if count == 0:
                continue

            average_probabilities = {
                category: total / count
                for category, total in track_data[
                    "probability_sums"
                ].items()
            }

            category = max(
                average_probabilities,
                key=average_probabilities.get,
            )

            confidence = round(
                average_probabilities[category],
                2,
            )

            object_records.append({

                "object_id": track_id,

                "category": category,

                "confidence": confidence,

                "recyclability": self.classifier.recyclability_mapping.get(
                    category,
                    "Unknown",
                ),

                "detection_confidence": None,

                "classification_samples": count,

            })

        with open(
            frame_review_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                frame_records,
                file,
                indent=2,
            )

        return {

            "input_video_path": str(video_path),

            "video_path": str(output_path),

            "frame_review_path": str(frame_review_path),

            "total_objects": self.tracker.get_total_count(),

            "classified_objects": len(object_records),

            "objects": object_records,

            "processed_frames": frame_number,

        }
