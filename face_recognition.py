import os
import re
import shutil
import threading

import cv2
import numpy as np

from database import (
    get_student_label_map,
    get_students_for_training,
    mark_daily_attendance,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")
MODEL_PATH = os.path.join(TRAINER_DIR, "face_model.yml")

SAMPLES_REQUIRED = 30
FACE_SIZE = (200, 200)

# LBPH: lower confidence score means a closer match.
RECOGNITION_THRESHOLD = 75

FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

_model_lock = threading.Lock()
_cached_recognizer = None
_cached_model_mtime = None
_cached_cascade = None


def ensure_directories():
    """Ensure dataset and trainer directories exist."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(TRAINER_DIR, exist_ok=True)


def is_valid_student_id(student_id):
    """Validate Student ID to prevent path traversal and invalid filenames."""
    return bool(student_id and STUDENT_ID_PATTERN.match(student_id))


def get_student_dataset_dir(student_id):
    """Safely resolve dataset directory path for a given student ID."""
    if not is_valid_student_id(student_id):
        raise ValueError(
            "Student ID must be 1-32 characters using only letters, numbers, '-' or '_'."
        )

    dataset_root = os.path.abspath(DATASET_DIR)
    student_folder = os.path.abspath(os.path.join(dataset_root, student_id))
    if not student_folder.startswith(dataset_root + os.sep):
        raise ValueError("Invalid student dataset path.")

    return student_folder


def has_cv2_face_module():
    """Check whether opencv-contrib-python face module is available."""
    return hasattr(cv2, "face")


def model_exists():
    """Return True if the trained LBPH model file exists on disk."""
    return os.path.isfile(MODEL_PATH)


def load_face_cascade():
    """Load and cache the OpenCV Haar Cascade frontal face detector."""
    global _cached_cascade
    with _model_lock:
        if _cached_cascade is None or _cached_cascade.empty():
            cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
            if cascade.empty():
                raise RuntimeError("Haar Cascade file could not be loaded.")
            _cached_cascade = cascade
        return _cached_cascade


def open_camera(camera_index=0):
    """Open local webcam via OpenCV (retained for CLI/utility compatibility)."""
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        return None
    return camera


def invalidate_model_cache():
    """Clear the cached LBPH recognizer so next recognition reloads from disk."""
    global _cached_recognizer, _cached_model_mtime
    with _model_lock:
        _cached_recognizer = None
        _cached_model_mtime = None


def _get_cached_recognizer():
    """Load LBPH model from disk only when missing from cache or modified."""
    global _cached_recognizer, _cached_model_mtime

    if not has_cv2_face_module():
        raise RuntimeError(
            "OpenCV face module not found. Install opencv-contrib-python."
        )

    if not model_exists():
        raise FileNotFoundError(
            "Face recognition model not found. Please register at least one student first."
        )

    with _model_lock:
        current_mtime = os.path.getmtime(MODEL_PATH)
        if _cached_recognizer is None or _cached_model_mtime != current_mtime:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(MODEL_PATH)
            _cached_recognizer = recognizer
            _cached_model_mtime = current_mtime
        return _cached_recognizer


def train_model():
    """Train the LBPH face recognizer from all students in SQLite and dataset/."""
    ensure_directories()

    if not has_cv2_face_module():
        return False, "OpenCV face module not found. Install opencv-contrib-python."

    students = get_students_for_training()
    if not students:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        invalidate_model_cache()
        return False, "No registered students found for training."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    training_faces = []
    training_labels = []

    for student_id, label in students:
        try:
            student_folder = get_student_dataset_dir(student_id)
        except ValueError:
            continue

        if not os.path.isdir(student_folder):
            continue

        for image_name in sorted(os.listdir(student_folder)):
            if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            image_path = os.path.join(student_folder, image_name)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                image = cv2.resize(image, FACE_SIZE)
                training_faces.append(image)
                training_labels.append(label)

    if not training_faces:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        invalidate_model_cache()
        return False, "No face images found in dataset for training."

    recognizer.train(
        training_faces,
        np.array(training_labels, dtype=np.int32),
    )

    recognizer.save(MODEL_PATH)
    invalidate_model_cache()
    return True, "Face model trained successfully."


def decode_image_bytes(raw_bytes):
    """Decode uploaded JPEG/PNG image bytes into an OpenCV BGR frame."""
    if not raw_bytes:
        return None
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if np_arr.size == 0:
        return None
    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)


def detect_faces_gray(frame):
    """Convert frame to grayscale and run Haar Cascade face detection."""
    cascade = load_face_cascade()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected = cascade.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80),
    )
    return gray, detected


def prepare_student_folder(student_id):
    """Create a fresh dataset folder for a new student registration."""
    ensure_directories()
    student_folder = get_student_dataset_dir(student_id)
    if os.path.exists(student_folder):
        shutil.rmtree(student_folder, ignore_errors=True)
    os.makedirs(student_folder, exist_ok=True)
    return student_folder


def cleanup_student_folder(student_id):
    """Safely remove a student's dataset folder."""
    try:
        student_folder = get_student_dataset_dir(student_id)
    except ValueError:
        return
    if os.path.isdir(student_folder):
        shutil.rmtree(student_folder, ignore_errors=True)


def capture_face_sample(student_id, raw_bytes, sample_index):
    """Detect a single face in the frame, crop/resize, and save sample image."""
    frame = decode_image_bytes(raw_bytes)
    if frame is None:
        return {"ok": False, "status": "invalid_frame", "message": "Invalid camera frame."}

    student_folder = get_student_dataset_dir(student_id)
    os.makedirs(student_folder, exist_ok=True)

    gray, detected_faces = detect_faces_gray(frame)
    frame_height, frame_width = gray.shape[:2]

    if len(detected_faces) == 0:
        return {
            "ok": True,
            "status": "no_face",
            "message": "No face detected. Position your face clearly in front of the camera.",
            "frame_width": frame_width,
            "frame_height": frame_height,
            "boxes": [],
        }

    if len(detected_faces) > 1:
        boxes = [
            {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
            for (x, y, w, h) in detected_faces
        ]
        return {
            "ok": True,
            "status": "multiple_faces",
            "message": "Only one person should be in camera.",
            "frame_width": frame_width,
            "frame_height": frame_height,
            "boxes": boxes,
        }

    x, y, w, h = detected_faces[0]
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, FACE_SIZE)

    image_path = os.path.join(student_folder, f"{sample_index}.jpg")
    saved = cv2.imwrite(image_path, face)
    if not saved:
        return {
            "ok": False,
            "status": "save_error",
            "message": "Could not save captured face sample.",
        }

    return {
        "ok": True,
        "status": "captured",
        "count": sample_index,
        "required": SAMPLES_REQUIRED,
        "message": f"Captured sample {sample_index}/{SAMPLES_REQUIRED}",
        "frame_width": frame_width,
        "frame_height": frame_height,
        "boxes": [{"x": int(x), "y": int(y), "w": int(w), "h": int(h)}],
    }


def count_student_samples(student_id):
    """Count saved face sample images for a student."""
    try:
        student_folder = get_student_dataset_dir(student_id)
    except ValueError:
        return 0
    if not os.path.isdir(student_folder):
        return 0
    return sum(
        1
        for name in os.listdir(student_folder)
        if name.lower().endswith((".jpg", ".jpeg", ".png"))
    )


def get_student_sample_path(student_id):
    """Return path to a representative face sample image for previewing."""
    student_folder = get_student_dataset_dir(student_id)
    if not os.path.isdir(student_folder):
        return None
    preferred = os.path.join(student_folder, "1.jpg")
    if os.path.isfile(preferred):
        return preferred
    for name in sorted(os.listdir(student_folder)):
        if name.lower().endswith((".jpg", ".jpeg", ".png")):
            return os.path.join(student_folder, name)
    return None


def recognize_faces_in_frame(raw_bytes):
    """Detect and recognize faces in a webcam frame and mark daily attendance."""
    if not model_exists():
        return {
            "ok": False,
            "model_missing": True,
            "message": "Face recognition model not found. Please register at least one student first.",
            "results": [],
        }

    students = get_student_label_map()
    if not students:
        return {
            "ok": False,
            "model_missing": True,
            "message": "No registered students found in the database.",
            "results": [],
        }

    frame = decode_image_bytes(raw_bytes)
    if frame is None:
        return {
            "ok": False,
            "model_missing": False,
            "message": "Invalid camera frame received.",
            "results": [],
        }

    try:
        recognizer = _get_cached_recognizer()
        gray, detected_faces = detect_faces_gray(frame)
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "model_missing": True,
            "message": str(exc),
            "results": [],
        }
    except Exception as exc:
        return {
            "ok": False,
            "model_missing": False,
            "message": f"Face recognition error: {exc}",
            "results": [],
        }

    frame_height, frame_width = gray.shape[:2]
    results = []

    for (x, y, w, h) in detected_faces:
        face = gray[y : y + h, x : x + w]
        face = cv2.resize(face, FACE_SIZE)

        try:
            predicted_label, confidence = recognizer.predict(face)
        except cv2.error:
            continue

        if predicted_label in students and confidence < RECOGNITION_THRESHOLD:
            student_id, name = students[predicted_label]
            attendance_info = mark_daily_attendance(student_id)
            results.append(
                {
                    "recognized": True,
                    "student_id": student_id,
                    "name": name,
                    "confidence": round(float(confidence), 2),
                    "status": attendance_info["status"],
                    "short_status": attendance_info["short_status"],
                    "inserted": attendance_info["inserted"],
                    "date": attendance_info["date"],
                    "time": attendance_info["time"],
                    "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                    "color": "green",
                }
            )
        else:
            results.append(
                {
                    "recognized": False,
                    "student_id": None,
                    "name": "Unknown Face",
                    "confidence": round(float(confidence), 2),
                    "status": "Unknown Face",
                    "short_status": "Unknown Face",
                    "inserted": False,
                    "date": None,
                    "time": None,
                    "box": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                    "color": "red",
                }
            )

    return {
        "ok": True,
        "model_missing": False,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "results": results,
    }
