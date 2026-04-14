import base64
import io
import math
import os
import random
import re
import urllib.request
from datetime import datetime

import cv2
import mysql.connector
import numpy as np
from dotenv import load_dotenv
from fpdf import FPDF
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

try:
    from deepface import DeepFace

    DEEPFACE_AVAILABLE = True
except Exception:
    DeepFace = None
    DEEPFACE_AVAILABLE = False

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-change-this-secret")

FERPLUS_MODEL_URL = (
    "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/"
    "emotion_ferplus/model/emotion-ferplus-8.onnx"
)
FERPLUS_MODEL_DIR = os.path.join(app.root_path, "models")
FERPLUS_MODEL_PATH = os.path.join(FERPLUS_MODEL_DIR, "emotion-ferplus-8.onnx")
FERPLUS_LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
_ferplus_net = None
_ferplus_checked = False
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
EYE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
SMILE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")
_calibration_table_ready = False
_emotion_profile_table_ready = False
_clinic_admin_table_ready = False
_super_admin_table_ready = False

DEFAULT_EMOTION_PROFILES = {
    "Neutral": {
        "brightness": 128.0,
        "contrast": 42.0,
        "edge_density": 16.0,
        "eyes": 2.0,
        "smiles": 0.1,
        "quality": 58.0,
        "score_happy": 12.0,
        "score_sad": 16.0,
        "score_angry": 10.0,
        "score_neutral": 62.0,
    },
    "Happy": {
        "brightness": 136.0,
        "contrast": 47.0,
        "edge_density": 18.0,
        "eyes": 2.0,
        "smiles": 1.0,
        "quality": 60.0,
        "score_happy": 54.0,
        "score_sad": 12.0,
        "score_angry": 8.0,
        "score_neutral": 26.0,
    },
    "Sad": {
        "brightness": 110.0,
        "contrast": 50.0,
        "edge_density": 20.0,
        "eyes": 1.2,
        "smiles": 0.0,
        "quality": 58.0,
        "score_happy": 8.0,
        "score_sad": 52.0,
        "score_angry": 12.0,
        "score_neutral": 28.0,
    },
    "Angry": {
        "brightness": 118.0,
        "contrast": 61.0,
        "edge_density": 28.0,
        "eyes": 1.6,
        "smiles": 0.0,
        "quality": 60.0,
        "score_happy": 5.0,
        "score_sad": 14.0,
        "score_angry": 58.0,
        "score_neutral": 23.0,
    },
}


def get_db_connection():
    db_host = os.getenv("MYSQL_HOST") or os.getenv("DB_HOST") or "localhost"
    db_user = os.getenv("MYSQL_USER") or os.getenv("DB_USER") or "root"
    db_password = os.getenv("MYSQL_PASSWORD") or os.getenv("DB_PASSWORD") or ""
    db_name = os.getenv("MYSQL_DB") or os.getenv("DB_NAME") or "vellocare"
    return mysql.connector.connect(
        host=db_host,
        user=db_user,
        password=db_password,
        database=db_name,
        autocommit=True,
    )


def ensure_calibration_table():
    global _calibration_table_ready
    if _calibration_table_ready:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS emotion_calibrations (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL UNIQUE,
            baseline_brightness DECIMAL(8,2) NOT NULL,
            baseline_contrast DECIMAL(8,2) NOT NULL,
            baseline_edges DECIMAL(8,2) NOT NULL,
            baseline_eyes DECIMAL(8,2) NOT NULL,
            baseline_quality DECIMAL(8,2) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )
    cursor.close()
    conn.close()
    _calibration_table_ready = True


def get_user_calibration(user_id):
    ensure_calibration_table()
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT baseline_brightness, baseline_contrast, baseline_edges, baseline_eyes, baseline_quality
        FROM emotion_calibrations
        WHERE user_id = %s
        """,
        (user_id,),
    )
    data = cursor.fetchone()
    cursor.close()
    conn.close()
    return data


def save_user_calibration(user_id, baseline):
    ensure_calibration_table()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO emotion_calibrations
            (user_id, baseline_brightness, baseline_contrast, baseline_edges, baseline_eyes, baseline_quality)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            baseline_brightness = VALUES(baseline_brightness),
            baseline_contrast = VALUES(baseline_contrast),
            baseline_edges = VALUES(baseline_edges),
            baseline_eyes = VALUES(baseline_eyes),
            baseline_quality = VALUES(baseline_quality)
        """,
        (
            user_id,
            baseline["brightness"],
            baseline["contrast"],
            baseline["edges"],
            baseline["eyes"],
            baseline["quality"],
        ),
    )
    cursor.close()
    conn.close()


def ensure_emotion_profile_table():
    global _emotion_profile_table_ready
    if _emotion_profile_table_ready:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS emotion_profiles (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            emotion_label VARCHAR(20) NOT NULL,
            brightness DECIMAL(8,2) NOT NULL,
            contrast DECIMAL(8,2) NOT NULL,
            edge_density DECIMAL(8,2) NOT NULL,
            eyes DECIMAL(8,2) NOT NULL,
            smiles DECIMAL(8,2) NOT NULL,
            quality DECIMAL(8,2) NOT NULL,
            score_happy DECIMAL(8,2) NOT NULL,
            score_sad DECIMAL(8,2) NOT NULL,
            score_angry DECIMAL(8,2) NOT NULL,
            score_neutral DECIMAL(8,2) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY uq_user_emotion (user_id, emotion_label),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        )
        """
    )
    cursor.close()
    conn.close()
    _emotion_profile_table_ready = True


def ensure_appointments_status_columns():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("ALTER TABLE appointments ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'PENDING'")
    except mysql.connector.Error:
        pass
    try:
        cursor.execute("ALTER TABLE appointments ADD COLUMN approved_at TIMESTAMP NULL DEFAULT NULL")
    except mysql.connector.Error:
        pass
    try:
        cursor.execute("ALTER TABLE appointments ADD COLUMN reviewed_reason TEXT NULL")
    except mysql.connector.Error:
        pass
    try:
        cursor.execute("ALTER TABLE appointments ADD COLUMN reviewed_by VARCHAR(120) NULL")
    except mysql.connector.Error:
        pass
    try:
        cursor.execute("ALTER TABLE appointments ADD COLUMN reviewed_at TIMESTAMP NULL DEFAULT NULL")
    except mysql.connector.Error:
        pass
    cursor.close()
    conn.close()


def ensure_clinic_admin_table():
    global _clinic_admin_table_ready
    if _clinic_admin_table_ready:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS clinic_admins (
            id INT AUTO_INCREMENT PRIMARY KEY,
            clinic_name VARCHAR(120) NOT NULL,
            admin_name VARCHAR(120) NOT NULL,
            email VARCHAR(120) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    seed_admins = [
        ("Christian Medical College Hospital", "CMC Admin", "admin.cmc@vellocare.local"),
        ("Apollo KH Hospital", "Apollo Admin", "admin.apollo@vellocare.local"),
        ("Sree Balaji Medical Centre", "Balaji Admin", "admin.balaji@vellocare.local"),
    ]
    default_password_hash = generate_password_hash("clinic123")
    for clinic_name, admin_name, email in seed_admins:
        cursor.execute("SELECT id FROM clinic_admins WHERE email = %s", (email,))
        exists = cursor.fetchone()
        if not exists:
            cursor.execute(
                """
                INSERT INTO clinic_admins (clinic_name, admin_name, email, password_hash, is_active)
                VALUES (%s, %s, %s, %s, TRUE)
                """,
                (clinic_name, admin_name, email, default_password_hash),
            )
    cursor.close()
    conn.close()
    _clinic_admin_table_ready = True


def clinic_admin_required():
    return "clinic_admin_id" in session


def ensure_super_admin_table():
    global _super_admin_table_ready
    if _super_admin_table_ready:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS super_admins (
            id INT AUTO_INCREMENT PRIMARY KEY,
            name VARCHAR(120) NOT NULL,
            email VARCHAR(120) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            is_active BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    default_email = "superadmin@vellocare.local"
    cursor.execute("SELECT id FROM super_admins WHERE email = %s", (default_email,))
    exists = cursor.fetchone()
    if not exists:
        cursor.execute(
            """
            INSERT INTO super_admins (name, email, password_hash, is_active)
            VALUES (%s, %s, %s, TRUE)
            """,
            ("VelloCare Super Admin", default_email, generate_password_hash("super123")),
        )
    cursor.close()
    conn.close()
    _super_admin_table_ready = True


def super_admin_required():
    return "super_admin_id" in session


def get_user_emotion_profiles(user_id):
    ensure_emotion_profile_table()
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT emotion_label, brightness, contrast, edge_density, eyes, smiles, quality,
               score_happy, score_sad, score_angry, score_neutral
        FROM emotion_profiles
        WHERE user_id = %s
        """,
        (user_id,),
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    profiles = {}
    for row in rows:
        label = row["emotion_label"]
        profiles[label] = row
    return profiles


def save_emotion_profile(user_id, label, profile):
    ensure_emotion_profile_table()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO emotion_profiles
            (user_id, emotion_label, brightness, contrast, edge_density, eyes, smiles, quality,
             score_happy, score_sad, score_angry, score_neutral)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            brightness = VALUES(brightness),
            contrast = VALUES(contrast),
            edge_density = VALUES(edge_density),
            eyes = VALUES(eyes),
            smiles = VALUES(smiles),
            quality = VALUES(quality),
            score_happy = VALUES(score_happy),
            score_sad = VALUES(score_sad),
            score_angry = VALUES(score_angry),
            score_neutral = VALUES(score_neutral)
        """,
        (
            user_id,
            label,
            profile["brightness"],
            profile["contrast"],
            profile["edge_density"],
            profile["eyes"],
            profile["smiles"],
            profile["quality"],
            profile["score_happy"],
            profile["score_sad"],
            profile["score_angry"],
            profile["score_neutral"],
        ),
    )
    cursor.close()
    conn.close()


def current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
    user = cursor.fetchone()
    cursor.close()
    conn.close()
    return user


def login_required():
    return "user_id" in session


def pick_label_from_scores(scores):
    if not scores:
        return "Neutral"
    return max(scores, key=scores.get)


def apply_bias_profile(scores, bias_mode="balanced", bias_strength=0.0, sad_bias=None, angry_bias=None, cues=None):
    if not scores:
        return scores
    if bias_mode != "counseling":
        return normalize_scores(scores)

    strength = float(max(0.0, min(30.0, bias_strength)))
    adjusted = dict(scores)
    sad_strength = float(max(0.0, min(30.0, sad_bias if sad_bias is not None else strength)))
    angry_strength = float(max(0.0, min(30.0, angry_bias if angry_bias is not None else strength)))
    neutral_pull = max(sad_strength, angry_strength) * 0.9
    adjusted["Neutral"] = max(0.0, adjusted.get("Neutral", 0.0) - neutral_pull)
    adjusted["Sad"] = adjusted.get("Sad", 0.0) + (sad_strength * 0.55)
    adjusted["Angry"] = adjusted.get("Angry", 0.0) + (angry_strength * 0.55)

    if cues:
        if cues.get("eyes", 2) <= 1 and cues.get("brightness", 128) < 122:
            adjusted["Sad"] += 7.0
        if cues.get("contrast", 0) > 58 and cues.get("edge_density", 0) > 25:
            adjusted["Angry"] += 7.0

    return normalize_scores(adjusted)


def classify_emotion_from_frame(
    frame,
    return_details=False,
    bias_mode="balanced",
    bias_strength=0.0,
    sad_bias=None,
    angry_bias=None,
    calibration=None,
    emotion_profiles=None,
):
    deepface_emotion, deepface_scores = classify_emotion_deepface(frame, return_details=True)
    if deepface_emotion:
        deepface_scores = apply_bias_profile(
            deepface_scores, bias_mode, bias_strength, sad_bias=sad_bias, angry_bias=angry_bias
        )
        deepface_emotion = pick_label_from_scores(deepface_scores)
        if return_details:
            confidence = score_margin(deepface_scores)
            return deepface_emotion, {"engine": "deepface", "scores": deepface_scores, "confidence": confidence}
        return deepface_emotion

    onnx_emotion, onnx_scores, onnx_meta = classify_emotion_onnx(
        frame, calibration=calibration, emotion_profiles=emotion_profiles
    )
    if onnx_emotion:
        onnx_scores = apply_bias_profile(
            onnx_scores,
            bias_mode,
            bias_strength,
            sad_bias=sad_bias,
            angry_bias=angry_bias,
            cues=onnx_meta.get("cues"),
        )
        onnx_emotion = pick_label_from_scores(onnx_scores)
        if return_details:
            return onnx_emotion, {
                "engine": "onnx-ferplus",
                "scores": onnx_scores,
                "confidence": onnx_meta.get("confidence", 0.0),
                "quality": onnx_meta.get("quality", 0.0),
                "cues": onnx_meta.get("cues", {}),
                "profile_affinity": onnx_meta.get("profile_affinity", {}),
            }
        return onnx_emotion

    # Fallback heuristic when DeepFace is unavailable or cannot infer a label.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        if return_details:
            base_scores = apply_bias_profile(
                {"Happy": 0, "Sad": 0, "Angry": 0, "Neutral": 100},
                bias_mode,
                bias_strength,
                sad_bias=sad_bias,
                angry_bias=angry_bias,
            )
            return "Neutral", {
                "engine": "fallback",
                "scores": base_scores,
                "confidence": 0.0,
                "quality": 0.0,
            }
        return "Neutral"

    x, y, w, h = faces[0]
    roi_gray = gray[y : y + h, x : x + w]
    smiles = SMILE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.5, minNeighbors=8, minSize=(25, 25))
    eyes = EYE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))

    if len(smiles) > 0:
        if return_details:
            base_scores = apply_bias_profile(
                {"Happy": 82, "Sad": 6, "Angry": 4, "Neutral": 8},
                bias_mode,
                bias_strength,
                sad_bias=sad_bias,
                angry_bias=angry_bias,
            )
            return "Happy", {
                "engine": "fallback",
                "scores": base_scores,
                "confidence": 68.0,
                "quality": 60.0,
            }
        return "Happy"

    brightness = float(np.mean(roi_gray))
    contrast = float(np.std(roi_gray))
    edge_density = cv2.Canny(roi_gray, 80, 160).mean()

    if contrast > 55 and edge_density > 26:
        if return_details:
            base_scores = apply_bias_profile(
                {"Happy": 4, "Sad": 16, "Angry": 66, "Neutral": 14},
                bias_mode,
                bias_strength,
                sad_bias=sad_bias,
                angry_bias=angry_bias,
            )
            return "Angry", {
                "engine": "fallback",
                "scores": base_scores,
                "confidence": 52.0,
                "quality": 58.0,
            }
        return "Angry"
    if brightness < 112 and len(eyes) <= 1:
        if return_details:
            base_scores = apply_bias_profile(
                {"Happy": 6, "Sad": 62, "Angry": 12, "Neutral": 20},
                bias_mode,
                bias_strength,
                sad_bias=sad_bias,
                angry_bias=angry_bias,
            )
            return "Sad", {
                "engine": "fallback",
                "scores": base_scores,
                "confidence": 42.0,
                "quality": 56.0,
            }
        return "Sad"
    if brightness < 102:
        if return_details:
            base_scores = apply_bias_profile(
                {"Happy": 5, "Sad": 58, "Angry": 11, "Neutral": 26},
                bias_mode,
                bias_strength,
                sad_bias=sad_bias,
                angry_bias=angry_bias,
            )
            return "Sad", {
                "engine": "fallback",
                "scores": base_scores,
                "confidence": 32.0,
                "quality": 54.0,
            }
        return "Sad"
    if return_details:
        base_scores = apply_bias_profile(
            {"Happy": 8, "Sad": 12, "Angry": 10, "Neutral": 70},
            bias_mode,
            bias_strength,
            sad_bias=sad_bias,
            angry_bias=angry_bias,
        )
        return "Neutral", {
            "engine": "fallback",
            "scores": base_scores,
            "confidence": 20.0,
            "quality": 55.0,
        }
    return "Neutral"


def map_deepface_emotion(emotion_name):
    if not emotion_name:
        return None
    key = emotion_name.lower()
    if key == "happy":
        return "Happy"
    if key == "sad":
        return "Sad"
    if key in {"angry", "disgust"}:
        return "Angry"
    if key in {"neutral", "fear", "surprise"}:
        return "Neutral"
    return "Neutral"


def map_deepface_scores(emotion_scores):
    if not emotion_scores:
        return None, None
    normalized = {str(k).lower(): float(v) for k, v in emotion_scores.items()}
    happy = normalized.get("happy", 0.0)
    sad = normalized.get("sad", 0.0)
    angry = normalized.get("angry", 0.0) + normalized.get("disgust", 0.0)
    neutral = normalized.get("neutral", 0.0)

    bucket = {
        "Happy": happy,
        "Sad": sad,
        "Angry": angry,
        "Neutral": neutral + normalized.get("fear", 0.0) + normalized.get("surprise", 0.0),
    }
    best_label = max(bucket, key=bucket.get)
    best_score = bucket[best_label]
    non_neutral_best = max(
        {"Happy": happy, "Sad": sad, "Angry": angry},
        key=lambda label: {"Happy": happy, "Sad": sad, "Angry": angry}[label],
    )
    non_neutral_score = {"Happy": happy, "Sad": sad, "Angry": angry}[non_neutral_best]

    # If neutral only barely wins, choose the strongest non-neutral signal.
    if best_label == "Neutral" and non_neutral_score >= 22 and (best_score - non_neutral_score) <= 12:
        return non_neutral_best, bucket
    return best_label, bucket


def classify_emotion_deepface(frame, return_details=False):
    if not DEEPFACE_AVAILABLE:
        return (None, None) if return_details else None
    try:
        result = DeepFace.analyze(
            img_path=frame,
            actions=["emotion"],
            enforce_detection=False,
            detector_backend="opencv",
            silent=True,
        )
        if isinstance(result, list):
            result = result[0] if result else {}
        emotion_scores = result.get("emotion", {})
        mapped_from_scores, mapped_bucket = map_deepface_scores(emotion_scores)
        if mapped_from_scores:
            if return_details:
                return mapped_from_scores, mapped_bucket
            return mapped_from_scores
        dominant = result.get("dominant_emotion")
        mapped = map_deepface_emotion(dominant)
        if return_details:
            return mapped, mapped_bucket or {"Happy": 0, "Sad": 0, "Angry": 0, "Neutral": 100}
        return mapped
    except Exception:
        return (None, None) if return_details else None


def ensure_ferplus_model():
    global _ferplus_checked
    if _ferplus_checked:
        return os.path.exists(FERPLUS_MODEL_PATH)
    _ferplus_checked = True
    if os.path.exists(FERPLUS_MODEL_PATH):
        return True
    try:
        os.makedirs(FERPLUS_MODEL_DIR, exist_ok=True)
        urllib.request.urlretrieve(FERPLUS_MODEL_URL, FERPLUS_MODEL_PATH)
        return True
    except Exception:
        return False


def get_ferplus_net():
    global _ferplus_net
    if _ferplus_net is not None:
        return _ferplus_net
    if not ensure_ferplus_model():
        return None
    try:
        _ferplus_net = cv2.dnn.readNetFromONNX(FERPLUS_MODEL_PATH)
        return _ferplus_net
    except Exception:
        return None


def map_ferplus_to_app_scores(raw_scores):
    neutral = raw_scores.get("neutral", 0.0) + raw_scores.get("surprise", 0.0)
    happy = raw_scores.get("happiness", 0.0)
    sad = raw_scores.get("sadness", 0.0) + raw_scores.get("fear", 0.0)
    angry = raw_scores.get("anger", 0.0) + raw_scores.get("disgust", 0.0) + raw_scores.get("contempt", 0.0)
    return {"Happy": happy, "Sad": sad, "Angry": angry, "Neutral": neutral}


def score_margin(scores):
    if not scores:
        return 0.0
    ordered = sorted(scores.values(), reverse=True)
    if len(ordered) < 2:
        return float(ordered[0])
    return float(ordered[0] - ordered[1])


def normalize_scores(scores):
    total = float(sum(scores.values())) or 1.0
    return {key: float(value * 100.0 / total) for key, value in scores.items()}


def apply_profile_fusion(app_scores, cues, quality, emotion_profiles=None):
    if not emotion_profiles:
        return app_scores, {}, "none"

    adjusted = dict(app_scores)
    affinities = {}
    profile_source = "user" if all(label in emotion_profiles for label in ["Happy", "Sad", "Angry", "Neutral"]) else "default"
    fusion_scale = 20.0 if profile_source == "user" else 10.0
    for emotion_label in ["Happy", "Sad", "Angry", "Neutral"]:
        profile = emotion_profiles.get(emotion_label)
        if not profile:
            continue
        dist = 0.0
        dist += abs(cues.get("brightness", 0.0) - float(profile.get("brightness", 0.0))) / 40.0
        dist += abs(cues.get("contrast", 0.0) - float(profile.get("contrast", 0.0))) / 24.0
        dist += abs(cues.get("edge_density", 0.0) - float(profile.get("edge_density", 0.0))) / 22.0
        dist += abs(cues.get("eyes", 0.0) - float(profile.get("eyes", 0.0))) / 1.5
        dist += abs(cues.get("smiles", 0.0) - float(profile.get("smiles", 0.0))) / 1.3
        dist += abs(quality - float(profile.get("quality", 0.0))) / 25.0
        dist += abs(app_scores["Happy"] - float(profile.get("score_happy", 0.0))) / 32.0
        dist += abs(app_scores["Sad"] - float(profile.get("score_sad", 0.0))) / 32.0
        dist += abs(app_scores["Angry"] - float(profile.get("score_angry", 0.0))) / 32.0
        dist += abs(app_scores["Neutral"] - float(profile.get("score_neutral", 0.0))) / 32.0

        affinity = math.exp(-0.9 * dist)
        affinities[emotion_label] = round(float(affinity), 3)
        adjusted[emotion_label] += affinity * fusion_scale

    adjusted = normalize_scores(adjusted)
    return adjusted, affinities, profile_source


def apply_expression_corrections(app_scores, roi_gray, calibration=None):
    corrected = dict(app_scores)
    smiles = SMILE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.5, minNeighbors=8, minSize=(25, 25))
    eyes = EYE_CASCADE.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
    brightness = float(np.mean(roi_gray))
    contrast = float(np.std(roi_gray))
    edge_density = float(cv2.Canny(roi_gray, 80, 160).mean())

    if len(smiles) > 0:
        corrected["Happy"] += 7
        corrected["Neutral"] -= 4

    if brightness < 120 and len(eyes) <= 1:
        corrected["Sad"] += 8
        corrected["Neutral"] -= 5
    elif brightness < 108:
        corrected["Sad"] += 4
        corrected["Neutral"] -= 2

    if contrast > 56 and edge_density > 24 and len(smiles) == 0:
        corrected["Angry"] += 9
        corrected["Neutral"] -= 5
    elif edge_density > 31:
        corrected["Angry"] += 3
        corrected["Neutral"] -= 1

    for key in corrected:
        corrected[key] = max(0.0, corrected[key])

    if calibration:
        brightness_delta = brightness - float(calibration.get("baseline_brightness", brightness))
        contrast_delta = contrast - float(calibration.get("baseline_contrast", contrast))
        edge_delta = edge_density - float(calibration.get("baseline_edges", edge_density))
        eye_delta = len(eyes) - float(calibration.get("baseline_eyes", len(eyes)))

        if brightness_delta < -10 and eye_delta < -0.3:
            corrected["Sad"] += 8
            corrected["Neutral"] -= 5
        if contrast_delta > 6 and edge_delta > 3:
            corrected["Angry"] += 8
            corrected["Neutral"] -= 5

    corrected = normalize_scores(corrected)
    return corrected, {
        "smiles": int(len(smiles)),
        "eyes": int(len(eyes)),
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "edge_density": round(edge_density, 1),
    }


def classify_emotion_onnx(frame, calibration=None, emotion_profiles=None):
    net = get_ferplus_net()
    if net is None:
        return None, None, {"confidence": 0.0, "quality": 0.0}
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.2, 4)
        if len(faces) > 0:
            # Pick the largest detected face for more stable expression inference.
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            roi = gray[y : y + h, x : x + w]
        else:
            return None, None, {"confidence": 0.0, "quality": 0.0}

        face_ratio = float((w * h) / (gray.shape[0] * gray.shape[1]))
        sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())
        brightness = float(np.mean(roi))
        face_score = min(max(face_ratio * 520, 0), 100)
        sharp_score = min(max(sharpness / 1.8, 0), 100)
        bright_score = max(0, 100 - abs(brightness - 128))
        quality = round((0.45 * face_score) + (0.35 * sharp_score) + (0.20 * bright_score), 1)
        if quality < 35:
            return None, None, {"confidence": 0.0, "quality": quality}

        roi = cv2.resize(roi, (64, 64))
        roi = cv2.equalizeHist(roi)
        # FER+ ONNX performs better with raw 0-255 grayscale (not 0-1 scaled).
        roi = roi.astype("float32")
        blob = cv2.dnn.blobFromImage(roi, scalefactor=1.0, size=(64, 64), mean=(0,), swapRB=False, crop=False)
        net.setInput(blob)
        output = net.forward().flatten()
        if output.size == 0:
            return None, None, {"confidence": 0.0, "quality": quality}

        exps = np.exp(output - np.max(output))
        probs = exps / np.sum(exps)
        raw_scores = {label: float(prob * 100.0) for label, prob in zip(FERPLUS_LABELS, probs)}
        app_scores = map_ferplus_to_app_scores(raw_scores)
        app_scores = normalize_scores(app_scores)
        # Very small neutral damping to avoid sticky neutral without over-biasing.
        app_scores["Neutral"] *= 0.96
        app_scores = normalize_scores(app_scores)
        app_scores, cues = apply_expression_corrections(app_scores, roi, calibration=calibration)
        app_scores, profile_affinity, profile_source = apply_profile_fusion(
            app_scores, cues, quality, emotion_profiles=emotion_profiles
        )
        label = max(app_scores, key=app_scores.get)
        confidence = round(score_margin(app_scores), 1)
        # If neutral is only slightly above a non-neutral emotion, keep the non-neutral signal.
        non_neutral = {"Happy": app_scores["Happy"], "Sad": app_scores["Sad"], "Angry": app_scores["Angry"]}
        best_non_neutral = max(non_neutral, key=non_neutral.get)
        if label == "Neutral" and non_neutral[best_non_neutral] >= 28 and (
            app_scores["Neutral"] - non_neutral[best_non_neutral]
        ) <= 7:
            label = best_non_neutral
            confidence = round(abs(app_scores[label] - app_scores["Neutral"]), 1)
        if label == "Neutral" and non_neutral[best_non_neutral] >= 32 and cues["contrast"] > 61:
            label = best_non_neutral
            confidence = max(confidence, 18.0)
        return label, app_scores, {
            "confidence": confidence,
            "quality": quality,
            "cues": cues,
            "profile_affinity": profile_affinity,
            "profile_source": profile_source,
        }
    except Exception:
        return None, None, {"confidence": 0.0, "quality": 0.0}


def detect_emotion_opencv():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return "Neutral", "Webcam not available. Using neutral mood."

    labels = []
    engine_used = "fallback"
    started = datetime.now()
    while (datetime.now() - started).total_seconds() < 4:
        ok, frame = cap.read()
        if not ok:
            continue
        label, details = classify_emotion_from_frame(frame, return_details=True)
        labels.append(label)
        if details and details.get("engine") in {"deepface", "onnx-ferplus"}:
            engine_used = details.get("engine")
    cap.release()
    cv2.destroyAllWindows()

    if not labels:
        return "Neutral", "No frame captured."
    # Prefer non-neutral results if present to avoid always defaulting to neutral.
    non_neutral = [label for label in labels if label != "Neutral"]
    if non_neutral:
        label = max(set(non_neutral), key=non_neutral.count)
        if engine_used == "deepface":
            note = "DeepFace active."
        elif engine_used == "onnx-ferplus":
            note = "ONNX FER+ model active."
        else:
            note = "Running fallback detector."
        return label, note
    label = max(set(labels), key=labels.count)
    if engine_used == "deepface":
        note = "DeepFace active."
    elif engine_used == "onnx-ferplus":
        note = "ONNX FER+ model active."
    else:
        note = "Running fallback detector."
    return label, note


def decode_data_url_image(frame_data):
    if "," in frame_data:
        frame_data = frame_data.split(",", 1)[1]
    image_bytes = base64.b64decode(frame_data)
    nparr = np.frombuffer(image_bytes, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def chatbot_reply(nickname, emotion, user_text, recent_turns=None):
    recent_turns = recent_turns or []
    text = user_text.lower().strip()
    recent_bot_text = " ".join((turn.get("bot", "") or "").lower() for turn in recent_turns[-4:])

    def pick_unique(options):
        shuffled = options[:]
        random.shuffle(shuffled)
        for option in shuffled:
            if option.lower() not in recent_bot_text:
                return option
        return random.choice(options)

    empathy_openers = [
        f"I am here with you, {nickname}.",
        f"I am right here for you, {nickname}.",
        f"Thank you for trusting me, {nickname}.",
        f"You matter, {nickname}, and we will get through this together.",
    ]
    grounding_lines = [
        "Let's take this one small step at a time.",
        "You don't have to fix everything at once.",
        "Even tiny progress right now is meaningful.",
        "We can handle this gently together.",
    ]
    followups = [
        "Do you want comfort right now, or a practical mini-plan?",
        "Would you like a 60-second reset first?",
        "Should we pick one tiny next step together?",
        "Want me to stay with you for one small action now?",
    ]
    sad_comfort_lines = [
        "I know this feels heavy, and you do not have to carry it alone.",
        "I am staying with you in this moment, one breath at a time.",
        "Even on hard days like this, you are stronger than you feel.",
    ]
    sad_motivation_lines = [
        "This feeling will pass, and we can start rebuilding from one tiny step.",
        "You have survived difficult moments before, and you can do this one too.",
        "You are not broken. You are healing, and that takes courage.",
    ]
    sad_followups = [
        "Tell me what hurts most right now, and I will help you unpack it gently.",
        "Want to do one tiny mood-lift together in the next 2 minutes?",
        "Would you like me to guide you through a calm reset right now?",
    ]

    opener = pick_unique(empathy_openers)
    grounding = pick_unique(grounding_lines)
    followup = pick_unique(followups)
    stress_signal = any(
        word in text
        for word in ["stress", "anxiety", "panic", "overwhelmed", "sad", "down", "lonely", "angry", "hurt"]
    ) or emotion in {"Sad", "Angry"}
    positive_signal = any(word in text for word in ["good", "great", "better", "happy", "fine"]) or emotion == "Happy"

    def compose(parts):
        msg = " ".join([p.strip() for p in parts if p and p.strip()])
        msg = re.sub(r"\s+", " ", msg).strip()
        if stress_signal and len(msg) > 210:
            msg = msg[:210].rsplit(" ", 1)[0] + "."
        if positive_signal and len(msg) < 140:
            msg += " Keep this rhythm going."
        return msg

    # Pull a tiny reflection from what user said so reply feels personal.
    reflection = ""
    if len(text) > 8:
        short_piece = user_text.strip()
        if len(short_piece) > 68:
            short_piece = short_piece[:68].rstrip() + "..."
        if short_piece:
            reflection = f'You said, "{short_piece}". '

    continuity = ""
    if recent_turns:
        last_user = (recent_turns[-1].get("user", "") or "").lower()
        if any(k in last_user for k in ["stress", "anxiety", "overwhelmed", "panic"]):
            continuity = "I remember you were feeling pressure earlier too. "
        elif any(k in last_user for k in ["sad", "down", "lonely"]):
            continuity = "I know this has been heavy for you. "
        elif any(k in last_user for k in ["sleep", "tired", "insomnia"]):
            continuity = "Sleep has been on your mind, and that matters. "

    if any(word in text for word in ["hello", "hi", "hey"]):
        return compose([f"Hey {nickname}. I am really glad you are here.", "How are you feeling in this moment?"])

    if text in {"good", "all good", "fine", "ok", "okay", "better", "great"}:
        return compose(
            [
                f"Nice to hear that, {nickname}.",
                pick_unique(
                    [
                        "Want to keep this good energy with one tiny health win right now?",
                        "Should we do a quick check-in on sleep, stress, or movement?",
                        "Do you want a short 2-minute wellness challenge?",
                    ]
                ),
            ]
        )

    if any(word in text for word in ["stress", "anxiety", "panic", "overwhelmed", "angry"]):
        return compose(
            [
                f"{opener} {reflection}{continuity}",
                "Let's do this together now: inhale 4s, hold 4s, exhale 6s for 5 rounds.",
                pick_unique(
                    [
                        grounding,
                        "You're not behind. You're recovering, and that matters.",
                        "You are safer than your stress is making you feel right now.",
                    ]
                ),
                pick_unique(
                    [
                        followup,
                        "Want me to guide the next 60 seconds with you?",
                        "Would you like a quick plan for the next 10 minutes?",
                    ]
                ),
            ]
        )

    if any(word in text for word in ["sad", "down", "low", "lonely", "hurt"]):
        return compose(
            [
                f"{opener} {reflection}{continuity}",
                pick_unique(sad_comfort_lines),
                "Try this gentle reset now: sip some water, relax your shoulders, and take fresh air for 2-3 minutes.",
                pick_unique(sad_motivation_lines),
                pick_unique(sad_followups),
            ]
        )

    if any(word in text for word in ["sleep", "tired", "insomnia"]):
        return compose(
            [
                f"{opener} {reflection}",
                "Let's make tonight easier: no screen for 30 minutes before bed, dim lights, and 2 minutes of slow breathing.",
                grounding,
                followup,
            ]
        )

    if any(word in text for word in ["diet", "food", "eat", "meal"]):
        return compose(
            [
                f"{opener} {reflection}",
                "No strict rules. For today, let's just do one balanced plate: protein + fiber + water.",
                grounding,
                followup,
            ]
        )

    if any(word in text for word in ["exercise", "workout", "walk", "gym"]):
        return compose(
            [
                f"{opener} {reflection}",
                "You don't need a perfect workout. A 10-15 minute walk counts and helps your mood too.",
                grounding,
                followup,
            ]
        )

    if emotion == "Happy":
        return compose(
            [
                f"{nickname}, I can feel your positive energy.",
                "Let's protect it with one tiny healthy win right now, maybe water + stretch.",
                "I am proud of this momentum.",
            ]
        )

    if emotion in {"Sad", "Angry"}:
        care_line = (
            pick_unique(sad_comfort_lines)
            if emotion == "Sad"
            else "Let's release some pressure from your body first, then we will think clearly."
        )
        boost_line = (
            pick_unique(sad_motivation_lines)
            if emotion == "Sad"
            else "You are in control of your next step, and I am with you."
        )
        return compose(
            [
                f"{opener} {reflection}{continuity}",
                care_line,
                boost_line,
                pick_unique([followup, "Want me to guide one simple step right now?"]),
            ]
        )

    return compose(
        [
            f"{opener} {reflection}{continuity}",
            pick_unique(
                [
                    "Tell me what feels heaviest right now, and I will stay with you through it.",
                    "If you want, we can pick one small thing and work through it together.",
                    "Talk to me like you would to a close friend. I am listening.",
                ]
            ),
            pick_unique([grounding, "We can go at your pace."]),
            pick_unique([followup, "What would help you most right now, comfort or action?"]),
        ]
    )


def health_suggestions(bmi, pulse, systolic, diastolic, stress_level):
    suggestions = []
    if bmi >= 25:
        suggestions.append("Aim for 30 minutes of brisk walking and reduce sugar portions.")
    elif bmi < 18.5:
        suggestions.append("Include protein-rich meals and consult a nutrition expert.")
    else:
        suggestions.append("Your BMI is in a healthy range. Maintain current diet and activity.")

    if pulse < 60:
        suggestions.append("Pulse is low. If dizziness appears, consult a doctor.")
    elif pulse > 100:
        suggestions.append("Pulse is high. Rest for 10 minutes and re-check.")
    else:
        suggestions.append("Pulse rate looks normal.")

    if systolic >= 140 or diastolic >= 90:
        suggestions.append("Blood pressure is high. Limit salt and seek medical advice.")
    elif systolic < 90 or diastolic < 60:
        suggestions.append("Blood pressure is low. Hydrate well and monitor symptoms.")
    else:
        suggestions.append("Blood pressure is within a healthy range.")

    if stress_level >= 7:
        suggestions.append("High stress detected. Do deep breathing and a short eye-relaxation break.")
    elif stress_level >= 4:
        suggestions.append("Moderate stress. Add 5-minute breaks between tasks.")
    else:
        suggestions.append("Stress level is low. Keep up your routine.")
    return suggestions


def clinic_recommendation_needed(bmi, stress_level, systolic, diastolic):
    return bmi >= 27 or stress_level >= 7 or systolic >= 140 or diastolic >= 90


VELLORE_CLINICS = [
    {
        "name": "Christian Medical College Hospital",
        "address": "Ida Scudder Rd, Vellore",
        "timings": "24 Hours",
        "focus": ["general", "cardio", "mental", "endocrine"],
        "why": "Comprehensive multi-specialty care with emergency support.",
    },
    {
        "name": "Apollo KH Hospital",
        "address": "Melvisharam, Vellore District",
        "timings": "8:00 AM - 8:00 PM",
        "focus": ["general", "cardio", "lifestyle"],
        "why": "Strong internal medicine and cardiovascular consultation.",
    },
    {
        "name": "Sree Balaji Medical Centre",
        "address": "Katpadi Road, Vellore",
        "timings": "9:00 AM - 7:00 PM",
        "focus": ["general", "lifestyle"],
        "why": "Accessible general checkups and follow-up care.",
    },
]


def recommended_clinic_tags(metrics):
    tags = ["general"]
    if int(metrics.get("systolic", 0)) >= 140 or int(metrics.get("diastolic", 0)) >= 90 or int(metrics.get("pulse", 0)) > 100:
        tags.append("cardio")
    if int(metrics.get("stress_level", 0)) >= 6 or metrics.get("emotion") in {"Sad", "Angry"}:
        tags.append("mental")
    if float(metrics.get("bmi", 0)) >= 27:
        tags.append("endocrine")
        tags.append("lifestyle")
    return tags


def rank_clinics(metrics):
    tags = recommended_clinic_tags(metrics)
    ranked = []
    for clinic in VELLORE_CLINICS:
        score = sum(1 for tag in tags if tag in clinic.get("focus", []))
        clinic_copy = dict(clinic)
        clinic_copy["score"] = score
        ranked.append(clinic_copy)
    ranked.sort(key=lambda c: c["score"], reverse=True)
    return ranked, tags


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()
        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid email or password.")
            return redirect(url_for("login"))
        session.pop("clinic_admin_id", None)
        session.pop("clinic_admin_name", None)
        session.pop("clinic_name", None)
        session.pop("super_admin_id", None)
        session.pop("super_admin_name", None)
        session["user_id"] = user["id"]
        session["nickname"] = user.get("nickname")
        if not user.get("nickname"):
            return redirect(url_for("nickname"))
        return redirect(url_for("emotion"))
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if password != confirm_password:
            flash("Passwords do not match.")
            return redirect(url_for("signup"))

        password_hash = generate_password_hash(password)
        conn = get_db_connection()
        cursor = conn.cursor()
        try:
            cursor.execute(
                "INSERT INTO users (full_name, email, password_hash) VALUES (%s, %s, %s)",
                (full_name, email, password_hash),
            )
        except mysql.connector.IntegrityError:
            flash("Email already exists.")
            cursor.close()
            conn.close()
            return redirect(url_for("signup"))
        cursor.close()
        conn.close()
        flash("Account created. Please login.")
        return redirect(url_for("login"))
    return render_template("signup.html")


@app.route("/clinic-login", methods=["GET", "POST"])
def clinic_login():
    ensure_clinic_admin_table()
    ensure_appointments_status_columns()
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM clinic_admins WHERE email = %s AND is_active = TRUE", (email,))
        admin = cursor.fetchone()
        cursor.close()
        conn.close()
        if not admin or not check_password_hash(admin["password_hash"], password):
            flash("Invalid clinic admin credentials.")
            return redirect(url_for("clinic_login"))
        session.pop("user_id", None)
        session.pop("nickname", None)
        session.pop("emotion", None)
        session.pop("chat_context", None)
        session["clinic_admin_id"] = admin["id"]
        session["clinic_admin_name"] = admin["admin_name"]
        session["clinic_name"] = admin["clinic_name"]
        return redirect(url_for("clinic_dashboard"))
    return render_template("clinic_login.html")


@app.route("/super-admin-login", methods=["GET", "POST"])
def super_admin_login():
    ensure_super_admin_table()
    ensure_clinic_admin_table()
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM super_admins WHERE email = %s AND is_active = TRUE", (email,))
        admin = cursor.fetchone()
        cursor.close()
        conn.close()
        if not admin or not check_password_hash(admin["password_hash"], password):
            flash("Invalid super admin credentials.")
            return redirect(url_for("super_admin_login"))
        session.clear()
        session["super_admin_id"] = admin["id"]
        session["super_admin_name"] = admin["name"]
        return redirect(url_for("super_admin_dashboard"))
    return render_template("super_admin_login.html")


@app.route("/super-admin-dashboard")
def super_admin_dashboard():
    if not super_admin_required():
        return redirect(url_for("super_admin_login"))
    ensure_clinic_admin_table()
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT id, clinic_name, admin_name, email, is_active, created_at
        FROM clinic_admins
        ORDER BY clinic_name ASC, admin_name ASC
        """
    )
    clinic_admins = cursor.fetchall()
    cursor.close()
    conn.close()
    clinic_names = [c["name"] for c in VELLORE_CLINICS]
    return render_template(
        "super_admin_dashboard.html",
        super_admin_name=session.get("super_admin_name", "Super Admin"),
        clinic_admins=clinic_admins,
        clinic_names=clinic_names,
    )


@app.route("/super-admin/clinic-admin/create", methods=["POST"])
def super_admin_create_clinic_admin():
    if not super_admin_required():
        return redirect(url_for("super_admin_login"))
    ensure_clinic_admin_table()
    clinic_name = request.form.get("clinic_name", "").strip()
    admin_name = request.form.get("admin_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "").strip()
    if not clinic_name or not admin_name or not email or not password:
        flash("All fields are required to create a clinic admin.")
        return redirect(url_for("super_admin_dashboard"))
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO clinic_admins (clinic_name, admin_name, email, password_hash, is_active)
            VALUES (%s, %s, %s, %s, TRUE)
            """,
            (clinic_name, admin_name, email, generate_password_hash(password)),
        )
        flash("Clinic admin created successfully.")
    except mysql.connector.IntegrityError:
        flash("Email already exists for another clinic admin.")
    cursor.close()
    conn.close()
    return redirect(url_for("super_admin_dashboard"))


@app.route("/super-admin/clinic-admin/<int:admin_id>/update", methods=["POST"])
def super_admin_update_clinic_admin(admin_id):
    if not super_admin_required():
        return redirect(url_for("super_admin_login"))
    ensure_clinic_admin_table()
    clinic_name = request.form.get("clinic_name", "").strip()
    admin_name = request.form.get("admin_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    is_active = request.form.get("is_active", "false").lower() == "true"
    new_password = request.form.get("new_password", "").strip()
    if not clinic_name or not admin_name or not email:
        flash("Clinic name, admin name, and email are required.")
        return redirect(url_for("super_admin_dashboard"))

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            UPDATE clinic_admins
            SET clinic_name = %s, admin_name = %s, email = %s, is_active = %s
            WHERE id = %s
            """,
            (clinic_name, admin_name, email, is_active, admin_id),
        )
        if new_password:
            cursor.execute(
                "UPDATE clinic_admins SET password_hash = %s WHERE id = %s",
                (generate_password_hash(new_password), admin_id),
            )
        flash("Clinic admin updated successfully.")
    except mysql.connector.IntegrityError:
        flash("Email already exists. Use a unique clinic admin email.")
    cursor.close()
    conn.close()
    return redirect(url_for("super_admin_dashboard"))


@app.route("/super-admin-logout")
def super_admin_logout():
    session.pop("super_admin_id", None)
    session.pop("super_admin_name", None)
    return redirect(url_for("super_admin_login"))


@app.route("/clinic-dashboard")
def clinic_dashboard():
    if not clinic_admin_required():
        return redirect(url_for("clinic_login"))
    ensure_appointments_status_columns()
    clinic_name = session.get("clinic_name")
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT a.id, a.patient_name, a.problem, a.preferred_time, a.status, a.reviewed_reason,
               a.reviewed_by, a.reviewed_at, a.created_at, u.full_name, u.email
        FROM appointments a
        JOIN users u ON a.user_id = u.id
        WHERE a.clinic_name = %s
        ORDER BY a.created_at DESC
        """,
        (clinic_name,),
    )
    requests = cursor.fetchall()
    cursor.close()
    conn.close()
    pending_requests = [row for row in requests if str(row.get("status", "")).upper() == "PENDING"]
    reviewed_requests = [row for row in requests if str(row.get("status", "")).upper() != "PENDING"]
    return render_template(
        "clinic_dashboard.html",
        clinic_name=clinic_name,
        admin_name=session.get("clinic_admin_name", "Clinic Admin"),
        pending_requests=pending_requests,
        reviewed_requests=reviewed_requests,
    )


@app.route("/clinic/appointment/<int:appointment_id>/decision", methods=["POST"])
def clinic_decision(appointment_id):
    if not clinic_admin_required():
        return redirect(url_for("clinic_login"))
    ensure_appointments_status_columns()
    decision = request.form.get("decision", "").strip().upper()
    reason = request.form.get("reason", "").strip()
    if decision not in {"APPROVED", "REJECTED"}:
        flash("Invalid decision.")
        return redirect(url_for("clinic_dashboard"))
    if decision == "REJECTED" and not reason:
        flash("Reason is required when rejecting a request.")
        return redirect(url_for("clinic_dashboard"))

    clinic_name = session.get("clinic_name")
    reviewed_by = session.get("clinic_admin_name", "Clinic Admin")
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id FROM appointments WHERE id = %s AND clinic_name = %s",
        (appointment_id, clinic_name),
    )
    row = cursor.fetchone()
    if not row:
        cursor.close()
        conn.close()
        flash("Appointment request not found for your clinic.")
        return redirect(url_for("clinic_dashboard"))

    if decision == "APPROVED":
        cursor.execute(
            """
            UPDATE appointments
            SET status = 'APPROVED', approved_at = NOW(), reviewed_reason = %s, reviewed_by = %s, reviewed_at = NOW()
            WHERE id = %s
            """,
            (reason or "Approved by clinic admin.", reviewed_by, appointment_id),
        )
    else:
        cursor.execute(
            """
            UPDATE appointments
            SET status = 'REJECTED', reviewed_reason = %s, reviewed_by = %s, reviewed_at = NOW()
            WHERE id = %s
            """,
            (reason, reviewed_by, appointment_id),
        )
    cursor.close()
    conn.close()
    flash(f"Appointment request {decision.lower()} successfully.")
    return redirect(url_for("clinic_dashboard"))


@app.route("/clinic-logout")
def clinic_logout():
    session.pop("clinic_admin_id", None)
    session.pop("clinic_admin_name", None)
    session.pop("clinic_name", None)
    return redirect(url_for("clinic_login"))


@app.route("/nickname", methods=["GET", "POST"])
def nickname():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    if request.method == "POST":
        nick = request.form.get("nickname", "").strip()
        if not nick:
            flash("Nickname is required.")
            return redirect(url_for("nickname"))
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET nickname = %s WHERE id = %s", (nick, user["id"]))
        cursor.close()
        conn.close()
        session["nickname"] = nick
        return redirect(url_for("emotion"))
    return render_template("nickname.html", user=user)


@app.route("/emotion", methods=["GET", "POST"])
def emotion():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    if request.method == "POST":
        detected_emotion = request.form.get("emotion", "Neutral")
        session["emotion"] = detected_emotion
        return redirect(url_for("chatbot"))
    return render_template("emotion.html", nickname=user["nickname"])


@app.route("/api/detect-emotion", methods=["POST"])
def api_detect_emotion():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401

    mode = request.json.get("mode", "server") if request.is_json else "server"
    bias_mode = request.json.get("bias_mode", "balanced") if request.is_json else "balanced"
    bias_strength = float(request.json.get("bias_strength", 0.0)) if request.is_json else 0.0
    sad_bias = float(request.json.get("sad_bias", bias_strength)) if request.is_json else bias_strength
    angry_bias = float(request.json.get("angry_bias", bias_strength)) if request.is_json else bias_strength
    user = current_user()
    calibration = get_user_calibration(user["id"]) if user else None
    emotion_profiles = get_user_emotion_profiles(user["id"]) if user else {}
    if len(emotion_profiles) < 4:
        merged_profiles = dict(DEFAULT_EMOTION_PROFILES)
        merged_profiles.update(emotion_profiles)
        emotion_profiles = merged_profiles
    if mode == "frame" and request.is_json:
        frame_data = request.json.get("frame", "")
        frame = decode_data_url_image(frame_data)
        if frame is None:
            return jsonify({"emotion": "Neutral", "note": "Could not parse frame."})
        emotion_name, details = classify_emotion_from_frame(
            frame,
            return_details=True,
            bias_mode=bias_mode,
            bias_strength=bias_strength,
            sad_bias=sad_bias,
            angry_bias=angry_bias,
            calibration=calibration,
            emotion_profiles=emotion_profiles,
        )
        if details and details.get("engine") == "deepface":
            note = "DeepFace active."
        elif details and details.get("engine") == "onnx-ferplus":
            note = "ONNX FER+ model active."
        else:
            note = "Running fallback detector."
        return jsonify(
            {
                "emotion": emotion_name,
                "note": note,
                "engine": details.get("engine") if details else "fallback",
                "scores": details.get("scores") if details else None,
                "confidence": details.get("confidence") if details else 0.0,
                "quality": details.get("quality") if details else 0.0,
                "bias_mode": bias_mode,
                "bias_strength": bias_strength,
                "sad_bias": sad_bias,
                "angry_bias": angry_bias,
                "calibrated": bool(calibration),
                "profiles_loaded": len(emotion_profiles),
                "profile_affinity": details.get("profile_affinity") if details else {},
                "profile_source": details.get("profile_source") if details else "none",
            }
        )

    emotion_name, note = detect_emotion_opencv()
    return jsonify({"emotion": emotion_name, "note": note})


@app.route("/api/emotion-calibrate", methods=["POST"])
def api_emotion_calibrate():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    user = current_user()
    frames = request.json.get("frames", []) if request.is_json else []
    if not frames:
        return jsonify({"error": "No frames provided"}), 400

    brightness_list = []
    contrast_list = []
    edges_list = []
    eyes_list = []
    quality_list = []

    for frame_data in frames[:16]:
        frame = decode_data_url_image(frame_data)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = FACE_CASCADE.detectMultiScale(gray, 1.2, 4)
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        roi = gray[y : y + h, x : x + w]
        if roi.size == 0:
            continue
        brightness_list.append(float(np.mean(roi)))
        contrast_list.append(float(np.std(roi)))
        edges_list.append(float(cv2.Canny(roi, 80, 160).mean()))
        eyes = EYE_CASCADE.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
        eyes_list.append(float(len(eyes)))
        face_ratio = float((w * h) / (gray.shape[0] * gray.shape[1]))
        sharpness = float(cv2.Laplacian(roi, cv2.CV_64F).var())
        face_score = min(max(face_ratio * 520, 0), 100)
        sharp_score = min(max(sharpness / 1.8, 0), 100)
        bright_score = max(0, 100 - abs(float(np.mean(roi)) - 128))
        quality = (0.45 * face_score) + (0.35 * sharp_score) + (0.20 * bright_score)
        quality_list.append(float(quality))

    if len(brightness_list) < 4:
        return jsonify({"error": "Face not detected clearly for calibration. Please try again in good lighting."}), 400

    baseline = {
        "brightness": round(float(np.mean(brightness_list)), 2),
        "contrast": round(float(np.mean(contrast_list)), 2),
        "edges": round(float(np.mean(edges_list)), 2),
        "eyes": round(float(np.mean(eyes_list)), 2),
        "quality": round(float(np.mean(quality_list)), 2),
    }
    save_user_calibration(user["id"], baseline)
    return jsonify({"ok": True, "baseline": baseline})


@app.route("/api/emotion-profile-calibrate", methods=["POST"])
def api_emotion_profile_calibrate():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    user = current_user()
    label = (request.json.get("label", "") if request.is_json else "").strip().capitalize()
    if label not in {"Happy", "Sad", "Angry", "Neutral"}:
        return jsonify({"error": "Invalid label"}), 400
    frames = request.json.get("frames", []) if request.is_json else []
    if not frames:
        return jsonify({"error": "No frames provided"}), 400

    calibration = get_user_calibration(user["id"])
    rows = []
    for frame_data in frames[:16]:
        frame = decode_data_url_image(frame_data)
        if frame is None:
            continue
        emotion_name, scores, meta = classify_emotion_onnx(frame, calibration=calibration)
        if not emotion_name or not scores:
            continue
        cues = meta.get("cues", {})
        rows.append(
            {
                "brightness": float(cues.get("brightness", 0.0)),
                "contrast": float(cues.get("contrast", 0.0)),
                "edge_density": float(cues.get("edge_density", 0.0)),
                "eyes": float(cues.get("eyes", 0.0)),
                "smiles": float(cues.get("smiles", 0.0)),
                "quality": float(meta.get("quality", 0.0)),
                "score_happy": float(scores.get("Happy", 0.0)),
                "score_sad": float(scores.get("Sad", 0.0)),
                "score_angry": float(scores.get("Angry", 0.0)),
                "score_neutral": float(scores.get("Neutral", 0.0)),
            }
        )
    if len(rows) < 4:
        return jsonify({"error": f"Could not capture enough valid {label} frames. Try better lighting."}), 400

    profile = {
        key: round(float(np.mean([row[key] for row in rows])), 2)
        for key in [
            "brightness",
            "contrast",
            "edge_density",
            "eyes",
            "smiles",
            "quality",
            "score_happy",
            "score_sad",
            "score_angry",
            "score_neutral",
        ]
    }
    save_emotion_profile(user["id"], label, profile)
    return jsonify({"ok": True, "label": label, "profile": profile})


@app.route("/api/emotion-profile-status")
def api_emotion_profile_status():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    user = current_user()
    profiles = get_user_emotion_profiles(user["id"])
    calibration = get_user_calibration(user["id"])
    labels = sorted(list(profiles.keys()))
    required = {"Neutral", "Sad", "Angry", "Happy"}
    profiles_complete = required.issubset(set(labels))
    calibrated = calibration is not None
    ready = True
    recommended_ready = calibrated and profiles_complete
    return jsonify(
        {
            "trained_labels": labels,
            "complete": profiles_complete,
            "count": len(labels),
            "calibrated": calibrated,
            "ready": ready,
            "recommended_ready": recommended_ready,
        }
    )


@app.route("/chatbot")
def chatbot():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    emotion_name = session.get("emotion", "Neutral")
    chats = []
    greeting = (
        f"Hello {user['nickname']}, you look happy today!"
        if emotion_name == "Happy"
        else f"Hello {user['nickname']}, you seem a little stressed. Let me help you."
        if emotion_name in {"Sad", "Angry"}
        else f"Hello {user['nickname']}, you look calm and steady today."
    )
    return render_template(
        "chatbot.html", nickname=user["nickname"], emotion=emotion_name, greeting=greeting, chats=chats
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if not login_required():
        return jsonify({"error": "Unauthorized"}), 401
    user = current_user()
    user_text = request.json.get("message", "").strip()
    if not user_text:
        return jsonify({"error": "Message required"}), 400
    emotion_name = session.get("emotion", "Neutral")
    recent_turns = session.get("chat_context", [])
    bot_text = chatbot_reply(user["nickname"], emotion_name, user_text, recent_turns=recent_turns)
    recent_turns.append({"user": user_text, "bot": bot_text})
    session["chat_context"] = recent_turns[-6:]

    now = datetime.now().strftime("%I:%M %p")
    return jsonify({"bot_message": bot_text, "timestamp": now})


@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    result = None
    clinics = []
    if request.method == "POST":
        weight = float(request.form.get("weight", "0"))
        height_cm = float(request.form.get("height", "0"))
        pulse = int(request.form.get("pulse", "0"))
        systolic = int(request.form.get("systolic", "0"))
        diastolic = int(request.form.get("diastolic", "0"))
        stress_level = int(request.form.get("stress_level", "1"))

        height_m = max(height_cm / 100.0, 0.1)
        bmi = round(weight / (height_m * height_m), 2)
        suggestions = health_suggestions(bmi, pulse, systolic, diastolic, stress_level)
        emotion_name = session.get("emotion", "Neutral")

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO health_records (user_id, emotion, bmi, pulse, systolic, diastolic, stress_level, suggestions)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user["id"],
                emotion_name,
                bmi,
                pulse,
                systolic,
                diastolic,
                stress_level,
                " | ".join(suggestions),
            ),
        )
        cursor.close()
        conn.close()
        session["latest_metrics"] = {
            "bmi": bmi,
            "pulse": pulse,
            "systolic": systolic,
            "diastolic": diastolic,
            "stress_level": stress_level,
            "emotion": emotion_name,
            "suggestions": suggestions,
        }
        result = session["latest_metrics"]
        if clinic_recommendation_needed(bmi, stress_level, systolic, diastolic):
            clinics = VELLORE_CLINICS
    return render_template("dashboard.html", nickname=user["nickname"], result=result, clinics=clinics)


@app.route("/appointment", methods=["POST"])
def appointment():
    if not login_required():
        return redirect(url_for("login"))
    ensure_appointments_status_columns()
    user = current_user()
    clinic_name = request.form.get("clinic_name", "").strip()
    patient_name = request.form.get("patient_name", "").strip()
    problem = request.form.get("problem", "").strip()
    preferred_time = request.form.get("preferred_time", "").strip()

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO appointments (user_id, clinic_name, patient_name, problem, preferred_time)
        VALUES (%s, %s, %s, %s, %s)
        """,
        (user["id"], clinic_name, patient_name, problem, preferred_time),
    )
    cursor.close()
    conn.close()
    flash("Appointment request submitted successfully.")
    return redirect(url_for("dashboard"))


@app.route("/appointments")
def appointments():
    if not login_required():
        return redirect(url_for("login"))
    ensure_appointments_status_columns()
    user = current_user()
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT clinic_name, patient_name, problem, preferred_time, status, approved_at, created_at,
               reviewed_reason, reviewed_by, reviewed_at
        FROM appointments
        WHERE user_id = %s
        ORDER BY created_at DESC
        """,
        (user["id"],),
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    approved_rows = [row for row in rows if str(row.get("status", "")).upper() == "APPROVED"]
    return render_template(
        "appointments.html",
        nickname=user["nickname"],
        full_name=user.get("full_name") or user["nickname"],
        appointments=rows,
        approved_appointments=approved_rows,
    )


@app.route("/report")
def report():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    metrics = session.get("latest_metrics")
    if not metrics:
        flash("Please complete health checks first.")
        return redirect(url_for("dashboard"))
    return render_template("report.html", nickname=user["nickname"], metrics=metrics)


@app.route("/clinics-recommendation")
def clinics_recommendation():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    metrics = session.get("latest_metrics")
    if not metrics:
        flash("Please complete health checks first.")
        return redirect(url_for("dashboard"))
    clinics, tags = rank_clinics(metrics)
    return render_template(
        "clinics.html",
        nickname=user["nickname"],
        full_name=user.get("full_name") or user["nickname"],
        metrics=metrics,
        clinics=clinics,
        tags=tags,
    )


@app.route("/download-report")
def download_report():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    metrics = session.get("latest_metrics")
    if not metrics:
        flash("No report data available.")
        return redirect(url_for("dashboard"))

    def make_pdf_safe(text):
        # Prevent rendering crashes on very long unbroken tokens.
        text = str(text).replace("\r", " ").replace("\n", " ")
        text = re.sub(r"\s+", " ", text).strip()
        chunks = []
        for token in text.split(" "):
            if len(token) <= 28:
                chunks.append(token)
                continue
            chunks.append(" ".join(token[i : i + 28] for i in range(0, len(token), 28)))
        return " ".join(chunks)

    def bmi_status(value):
        if value < 18.5:
            return "Underweight"
        if value < 25:
            return "Healthy"
        if value < 30:
            return "Overweight"
        return "High"

    def pulse_status(value):
        if value < 60:
            return "Low"
        if value <= 100:
            return "Normal"
        return "High"

    def bp_status(sys_val, dia_val):
        if sys_val >= 140 or dia_val >= 90:
            return "High"
        if sys_val < 90 or dia_val < 60:
            return "Low"
        return "Normal"

    def stress_status(value):
        if value <= 3:
            return "Low"
        if value <= 6:
            return "Moderate"
        return "High"

    now_str = datetime.now().strftime("%d %b %Y, %I:%M %p")
    bmi_val = float(metrics["bmi"])
    pulse_val = int(metrics["pulse"])
    sys_val = int(metrics["systolic"])
    dia_val = int(metrics["diastolic"])
    stress_val = int(metrics["stress_level"])

    pdf = FPDF()
    pdf.add_page()
    page_w = pdf.w - pdf.l_margin - pdf.r_margin

    # Header band
    pdf.set_fill_color(14, 111, 123)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", style="B", size=18)
    pdf.cell(page_w, 14, "VelloCare Health Report", ln=1, fill=True)
    pdf.set_font("Helvetica", size=11)
    pdf.cell(page_w, 8, f"Generated on {now_str}", ln=1, fill=True)
    pdf.set_text_color(20, 54, 70)
    pdf.ln(3)

    # Patient snapshot
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(page_w, 8, "Patient Snapshot", ln=1)
    pdf.set_font("Helvetica", size=11)
    pdf.set_fill_color(244, 251, 255)
    full_name = user.get("full_name") or user.get("nickname") or "User"
    pdf.cell(page_w / 2, 8, f"Name: {make_pdf_safe(full_name)}", border=1, fill=True)
    pdf.cell(page_w / 2, 8, f"Detected Emotion: {make_pdf_safe(metrics['emotion'])}", border=1, ln=1, fill=True)
    pdf.ln(3)

    # Metrics section
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(page_w, 8, "Clinical Metrics", ln=1)
    pdf.set_font("Helvetica", style="B", size=10)
    col_1 = page_w * 0.30
    col_2 = page_w * 0.26
    col_3 = page_w * 0.44
    pdf.set_fill_color(229, 243, 248)
    pdf.cell(col_1, 8, "Parameter", border=1, fill=True)
    pdf.cell(col_2, 8, "Value", border=1, fill=True)
    pdf.cell(col_3, 8, "Interpretation", border=1, ln=1, fill=True)

    pdf.set_font("Helvetica", size=10)
    rows = [
        ("BMI", f"{bmi_val:.2f}", bmi_status(bmi_val)),
        ("Pulse Rate", f"{pulse_val} bpm", pulse_status(pulse_val)),
        ("Blood Pressure", f"{sys_val}/{dia_val} mmHg", bp_status(sys_val, dia_val)),
        ("Stress Level", f"{stress_val}/10", stress_status(stress_val)),
    ]
    for name, value, interpretation in rows:
        pdf.cell(col_1, 8, make_pdf_safe(name), border=1)
        pdf.cell(col_2, 8, make_pdf_safe(value), border=1)
        pdf.cell(col_3, 8, make_pdf_safe(interpretation), border=1, ln=1)
    pdf.ln(3)

    # Suggestions
    pdf.set_font("Helvetica", style="B", size=12)
    pdf.cell(page_w, 8, "Recommendations", ln=1)
    pdf.set_font("Helvetica", size=11)
    for idx, item in enumerate(metrics["suggestions"], start=1):
        safe_item = make_pdf_safe(item)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(page_w, 7, f"{idx}. {safe_item}")
        pdf.ln(0.5)

    pdf.ln(2)
    pdf.set_font("Helvetica", style="I", size=9)
    pdf.set_text_color(90, 108, 118)
    pdf.multi_cell(
        page_w,
        5,
        "Note: This report is supportive and informational. "
        "For persistent symptoms or concerning values, consult a licensed medical professional.",
    )

    pdf_bytes = bytes(pdf.output(dest="S"))
    buffer = io.BytesIO(pdf_bytes)
    buffer.seek(0)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", full_name).strip("_") or "user"
    filename = f"vellocare_report_{safe_name}.pdf"
    return send_file(buffer, as_attachment=True, download_name=filename, mimetype="application/pdf")


@app.route("/progress")
def progress():
    if not login_required():
        return redirect(url_for("login"))
    user = current_user()
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        """
        SELECT bmi, pulse, stress_level, emotion, created_at
        FROM health_records
        WHERE user_id = %s
        ORDER BY created_at ASC
        """,
        (user["id"],),
    )
    records = cursor.fetchall()
    cursor.close()
    conn.close()
    return render_template("progress.html", nickname=user["nickname"], records=records)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)
