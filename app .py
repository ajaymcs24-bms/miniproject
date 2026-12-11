
import json
import logging
import sqlite3
import uuid
import hashlib
import time

from functools import wraps
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from flask import (
    Flask, abort, flash, jsonify, redirect,
    render_template, request, session, url_for
)

from werkzeug.security import (
    check_password_hash,
    generate_password_hash
)

from werkzeug.utils import secure_filename

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import Config
from dynamic_analyzer import analyze_dynamic_dataset
from health_risk_engine import build_health_assessment
from ai_interpreter import generate_ai_report


# ============================================================
# OPTIONAL GOVERNMENT DATA
# ============================================================

try:
    from government_data import (
        fetch_cgwb_groundwater,
        compare_uploaded_parameter
    )

    GOVERNMENT_DATA_AVAILABLE = True

except ImportError:
    fetch_cgwb_groundwater = None
    compare_uploaded_parameter = None
    GOVERNMENT_DATA_AVAILABLE = False


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

app.config.from_object(Config)

app.logger.setLevel(logging.INFO)


for folder in [
    Path(app.config["DATABASE"]).parent,
    Path(app.config["UPLOAD_FOLDER"]),
    Path(app.config["MODEL_FOLDER"]),
    Path(app.config["REPORT_FOLDER"])
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# DYNAMIC COLUMN CONFIGURATION
# ============================================================

POTABILITY_TARGET_ALIASES = [
    "potability",
    "potable",
    "water_potability"
]

TARGET_ALIASES = [
    "potability",
    "potable",
    "water_potability",
    "target",
    "label",
    "class",
    "water_quality_class",
    "quality_class",
    "quality_label"
]

ID_ALIASES = [
    "id",
    "_id",
    "sample_id",
    "record_id",
    "station_id",
    "well_id",
    "serial_number",
    "serial_no",
    "sl_no",
    "slno",
    "s_no",
    "row_id"
]

COORDINATE_ALIASES = [
    "latitude",
    "longitude",
    "lat",
    "lon",
    "long",
    "lng",
    "gps_latitude",
    "gps_longitude"
]


# ============================================================
# JSON SAFETY
# ============================================================

def make_json_safe(value):

    if value is None:
        return None

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        number = float(value)

        return number if np.isfinite(number) else None

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (str, int, bool)):
        return value

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if hasattr(value, "item"):
        try:
            return make_json_safe(value.item())
        except (ValueError, TypeError):
            pass

    return str(value)


def dumps_json(value):

    return json.dumps(
        make_json_safe(value),
        allow_nan=False,
        ensure_ascii=False
    )


# ============================================================
# DATABASE CONNECTION
# ============================================================

@contextmanager
def get_db():

    connection = sqlite3.connect(
        app.config["DATABASE"],
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    connection.execute("PRAGMA busy_timeout = 30000")

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ============================================================
# DATABASE MIGRATION
# ============================================================

def ensure_column(connection, table, column, definition):

    existing = {
        row["name"]
        for row in connection.execute(
            f"PRAGMA table_info({table})"
        ).fetchall()
    }

    if column not in existing:
        connection.execute(
            f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
        )


def init_db():

    with get_db() as connection:

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                user_category TEXT,
                purpose TEXT,
                purpose_details TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Uploaded',
                result_json TEXT,
                ai_report_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                model_path TEXT,
                model_name TEXT,
                training_report_id INTEGER,
                trained_at TIMESTAMP,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS ai_report_cache (
                cache_key TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                report_json TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            );
        """)

        ensure_column(
            connection,
            "users",
            "user_category",
            "TEXT"
        )

        ensure_column(
            connection,
            "users",
            "purpose",
            "TEXT"
        )

        ensure_column(
            connection,
            "users",
            "purpose_details",
            "TEXT"
        )


init_db()


# ============================================================
# AUTHENTICATION
# ============================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if "user_id" not in session:
            flash(
                "Please log in to continue.",
                "warning"
            )

            return redirect(url_for("login"))

        return function(*args, **kwargs)

    return wrapper


# ============================================================
# FILE VALIDATION
# ============================================================

def allowed_file(filename):

    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in app.config["ALLOWED_EXTENSIONS"]
    )


# ============================================================
# COLUMN HELPERS
# ============================================================

def normalize_column_name(name):

    import re

    value = str(name).strip().lower()

    value = re.sub(r"[^a-z0-9]+", "_", value)

    value = re.sub(r"_+", "_", value)

    return value.strip("_")


def find_potability_target(frame):

    for column in frame.columns:

        normalized = normalize_column_name(column)

        if normalized in POTABILITY_TARGET_ALIASES:
            return column

    return None


def find_general_target(frame):

    for column in frame.columns:

        normalized = normalize_column_name(column)

        if normalized in TARGET_ALIASES:
            return column

    return None


def is_metadata_feature(column, series):

    normalized = normalize_column_name(column)

    if normalized in ID_ALIASES:
        return True

    if normalized in COORDINATE_ALIASES:
        return True

    if normalized.endswith("_id"):
        return True

    if normalized.startswith("id_"):
        return True

    if "serial" in normalized:
        return True

    non_null = series.dropna()

    if len(non_null) >= 10:

        unique_ratio = (
            non_null.nunique() / len(non_null)
        )

        if unique_ratio >= 0.98:
            return True

    return False


def discover_ml_features(frame, target_column):

    features = []

    for column in frame.columns:

        if column == target_column:
            continue

        if is_metadata_feature(column, frame[column]):
            continue

        converted = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

        original_count = int(frame[column].notna().sum())

        numeric_count = int(converted.notna().sum())

        if original_count == 0:
            continue

        numeric_ratio = numeric_count / original_count

        if numeric_ratio >= 0.70:
            features.append(column)

    return features


def clean_dynamic_features(frame, feature_columns):

    data = pd.DataFrame(index=frame.index)

    for column in feature_columns:

        data[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove columns that contain no usable numeric values.
    data = data.dropna(
        axis=1,
        how="all"
    )

    return data


# ============================================================
# MACHINE LEARNING MODEL
# ============================================================

def make_model():

    return Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1
            )
        )
    ])


def build_prediction_result(
    frame,
    predictions,
    probabilities,
    mode,
    metrics=None,
    training_records=0,
    testing_records=0
):

    predictions = np.asarray(predictions)

    probabilities = np.asarray(probabilities)

    prediction_preview = []

    for index, prediction in enumerate(predictions[:20]):

        confidence = float(probabilities[index])

        prediction_preview.append({
            "record": index + 1,
            "prediction": str(prediction),
            "probability": round(
                confidence * 100,
                2
            )
        })

    class_counts = {}

    for value in predictions:

        key = str(value)

        class_counts[key] = (
            class_counts.get(key, 0) + 1
        )

    return {
        "mode": mode,
        "ml_status": "completed",
        "model_name": "Random Forest Classifier",
        "total_records": int(len(predictions)),
        "original_records": int(len(frame)),
        "class_counts": class_counts,
        "prediction_preview": prediction_preview,
        "metrics": metrics,
        "training_records": int(training_records),
        "testing_records": int(testing_records),
        "interpretation": (
            "Random Forest classification was performed using "
            "the detected numeric features and available target labels."
        ),
        "recommendations": [
            "Treat model predictions as screening estimates.",
            "Check the original measurements before making decisions.",
            "Use appropriate laboratory testing for drinking-water verification."
        ]
    }


# ============================================================
# DYNAMIC ANALYSIS
# ============================================================


def build_dynamic_result(frame, reason=""):

    """
    Build a complete dynamic analysis result.

    Every CSV column is retained in the analysis.
    Missing values are counted for every column, not
    only numeric measurement candidates.
    """

    dynamic = analyze_dynamic_dataset(frame)

    statistics = {}
    missing_values = {}
    outlier_counts = {}

    # --------------------------------------------------------
    # MISSING VALUES FOR EVERY CSV COLUMN
    # --------------------------------------------------------

    for column in frame.columns:

        missing_values[str(column)] = int(
            frame[column].isna().sum()
        )

    # --------------------------------------------------------
    # NUMERIC MEASUREMENT STATISTICS
    # --------------------------------------------------------

    parameter_statistics = dynamic.get(
        "parameter_statistics",
        {}
    )

    for column, original_values in parameter_statistics.items():

        values = dict(original_values)

        count = values.get(
            "count",
            values.get("valid_count", 0)
        )

        values["count"] = int(count or 0)

        # Always use the original DataFrame for missing counts.
        if column in frame.columns:
            values["missing"] = int(
                frame[column].isna().sum()
            )
        else:
            values["missing"] = int(
                values.get("missing", 0) or 0
            )

        values.setdefault("minimum", None)
        values.setdefault("maximum", None)
        values.setdefault("mean", None)
        values.setdefault("median", None)
        values.setdefault("std", None)
        values.setdefault("variance", None)
        values.setdefault("q1", None)
        values.setdefault("q3", None)
        values.setdefault("iqr", None)
        values.setdefault("range", None)
        values.setdefault("mode", None)
        values.setdefault("skewness", None)
        values.setdefault("kurtosis", None)
        values.setdefault("unique_values", 0)
        values.setdefault("outlier_count", 0)
        values.setdefault("outlier_percentage", 0)

        statistics[str(column)] = values

        outlier_counts[str(column)] = int(
            values.get("outlier_count", 0) or 0
        )

    # --------------------------------------------------------
    # COMPLETE DATASET SUMMARY
    # --------------------------------------------------------

    total_records = int(len(frame))
    total_columns = int(len(frame.columns))
    total_missing = int(frame.isna().sum().sum())

    complete_records = int(
        frame.notna().all(axis=1).sum()
    )

    incomplete_records = int(
        frame.isna().any(axis=1).sum()
    )

    duplicate_rows = int(
        frame.duplicated().sum()
    )

    completeness_percentage = (
        round(
            (
                (total_records * total_columns - total_missing)
                / (total_records * total_columns)
            ) * 100,
            2
        )
        if total_records > 0 and total_columns > 0
        else 0
    )

    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    data_quality = dict(
        dynamic.get("data_quality") or {}
    )

    data_quality.update({
        "total_records": total_records,
        "total_columns": total_columns,
        "total_missing": total_missing,
        "complete_records": complete_records,
        "incomplete_records": incomplete_records,
        "duplicate_rows": duplicate_rows,
        "completeness_percentage": completeness_percentage
    })

    # --------------------------------------------------------
    # COLUMN PROFILES
    # --------------------------------------------------------

    column_profiles = (
        dynamic.get("column_profiles") or {}
    )

    # --------------------------------------------------------
    # CATEGORICAL ANALYSIS
    # --------------------------------------------------------

    categorical_statistics = (
        dynamic.get("categorical_statistics") or {}
    )

    # --------------------------------------------------------
    # GEOGRAPHIC ANALYSIS
    # --------------------------------------------------------

    geographic_summary = (
        dynamic.get("geographic_summary") or {}
    )

    location_summary = (
        dynamic.get("location_summary") or {}
    )

    # --------------------------------------------------------
    # TEMPORAL ANALYSIS
    # --------------------------------------------------------

    historical_trends = (
        dynamic.get("historical_trends") or {}
    )

    # --------------------------------------------------------
    # COMPLETE RESULT
    # --------------------------------------------------------

    result = {

        "mode": "dynamic_analysis",

        "ml_status": "skipped",

        "ml_message": reason or (
            "Dynamic statistical analysis completed. "
            "No supervised prediction was performed."
        ),

        "model_name": None,

        "total_records": total_records,

        "original_records": total_records,

        "total_columns": total_columns,

        "duplicate_rows": duplicate_rows,

        "total_missing": total_missing,

        "complete_records": complete_records,

        "incomplete_records": incomplete_records,

        "completeness_percentage": completeness_percentage,

        # Every original column is represented here.
        "missing_values": missing_values,

        # Numeric measurement statistics.
        "parameter_statistics": statistics,

        "outlier_counts": outlier_counts,

        "numeric_parameters": dynamic.get(
            "numeric_parameters",
            []
        ),

        "parameter_units": dynamic.get(
            "parameter_units",
            {}
        ),

        "location_columns": dynamic.get(
            "location_columns",
            {}
        ),

        "date_columns": dynamic.get(
            "date_columns",
            []
        ),

        "target_columns": dynamic.get(
            "target_columns",
            []
        ),

        "id_columns": dynamic.get(
            "id_columns",
            []
        ),

        "correlations": dynamic.get(
            "correlations",
            []
        ),

        "location_summary": location_summary,

        "historical_trends": historical_trends,

        "data_quality": data_quality,

        "dataset_summary": dynamic.get(
            "dataset_summary",
            {}
        ),

        "column_profiles": column_profiles,

        "column_types": dynamic.get(
            "column_types",
            {}
        ),

        "all_numeric_columns": dynamic.get(
            "all_numeric_columns",
            []
        ),

        "numeric_metadata_columns": dynamic.get(
            "numeric_metadata_columns",
            []
        ),

        "all_numeric_statistics": dynamic.get(
            "all_numeric_statistics",
            {}
        ),

        "categorical_statistics": categorical_statistics,

        "geographic_summary": geographic_summary,

        "latitude_columns": dynamic.get(
            "latitude_columns",
            []
        ),

        "longitude_columns": dynamic.get(
            "longitude_columns",
            []
        ),

        "metadata_columns": dynamic.get(
            "metadata_columns",
            []
        ),

        "potable_count": None,

        "not_potable_count": None,

        "class_counts": {},

        "metrics": None,

        "prediction_preview": [],

        "training_records": 0,

        "testing_records": 0,

        "interpretation": (
            "The dataset was analysed using dynamic statistical "
            "analysis. Numeric measurements, categorical fields, "
            "geographic information, dates, identifiers, target "
            "labels and data quality were considered according "
            "to their detected column roles. No machine-learning "
            "prediction was made."
        ),

        "recommendations": [

            "Review the discovered measurement statistics.",

            "Confirm measurement units before comparing "
            "measurements against water-quality standards.",

            "Review missing values and duplicate records.",

            "Examine categorical and geographic distributions.",

            "Use suitable laboratory testing to verify "
            "drinking-water quality."

        ]
    }

    return make_json_safe(result)


# ============================================================
# MACHINE LEARNING WORKFLOW
# ============================================================

def analyze_csv(csv_path, user_id, report_id):

    frame = pd.read_csv(
        csv_path,
        low_memory=False
    )

    if frame.empty:
        raise ValueError(
            "Uploaded CSV contains no records."
        )

    if len(frame.columns) == 0:
        raise ValueError(
            "Uploaded CSV contains no columns."
        )

    # A general target is not automatically treated as potability.
    # Only an actual Potability target permits potable classification.

    target_column = find_potability_target(frame)

    if target_column is None:

        return build_dynamic_result(
            frame,
            "No recognized Potability target was found. "
            "All columns were analysed dynamically. "
            "No potable/not-potable prediction was made."
        )

    feature_columns = discover_ml_features(
        frame,
        target_column
    )

    if not feature_columns:

        return build_dynamic_result(
            frame,
            "No suitable numeric measurement features were found "
            "for supervised classification."
        )

    features = clean_dynamic_features(
        frame,
        feature_columns
    )

    if features.empty or features.shape[1] == 0:

        return build_dynamic_result(
            frame,
            "No usable numeric feature values were found."
        )

    labels = pd.to_numeric(
        frame.loc[features.index, target_column],
        errors="coerce"
    )

    valid = labels.isin([0, 1])

    features = features.loc[valid]

    labels = labels.loc[valid].astype(int)

    if len(features) < 10:

        return build_dynamic_result(
            frame,
            "At least 10 valid labelled records are required "
            "for Random Forest training."
        )

    if labels.nunique() != 2:

        return build_dynamic_result(
            frame,
            "The Potability target must contain both 0 and 1."
        )

    if labels.value_counts().min() < 2:

        return build_dynamic_result(
            frame,
            "Each Potability class needs at least two records."
        )

    # Load any previously saved user model.
    with get_db() as connection:

        model_record = connection.execute(
            """
            SELECT *
            FROM user_models
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()

    try:

        x_train, x_test, y_train, y_test = train_test_split(
            features,
            labels,
            test_size=0.2,
            random_state=42,
            stratify=labels
        )

    except ValueError as error:

        return build_dynamic_result(
            frame,
            "Model evaluation split failed: " + str(error)
        )

    evaluation_model = make_model()

    evaluation_model.fit(
        x_train,
        y_train
    )

    test_predictions = evaluation_model.predict(x_test)

    metrics = {
        "accuracy": round(
            accuracy_score(
                y_test,
                test_predictions
            ) * 100,
            2
        ),

        "precision": round(
            precision_score(
                y_test,
                test_predictions,
                zero_division=0
            ) * 100,
            2
        ),

        "recall": round(
            recall_score(
                y_test,
                test_predictions,
                zero_division=0
            ) * 100,
            2
        ),

        "f1_score": round(
            f1_score(
                y_test,
                test_predictions,
                zero_division=0
            ) * 100,
            2
        )
    }

    # Train the final model using all valid labelled records.
    final_model = make_model()

    final_model.fit(
        features,
        labels
    )

    model_path = (
        Path(app.config["MODEL_FOLDER"])
        / f"user_{user_id}_model.joblib"
    )

    temporary_path = model_path.with_suffix(".tmp")

    # Store the feature names with the model.
    # This prevents future CSV columns from being mixed up.
    model_package = {
        "model": final_model,
        "features": list(features.columns),
        "target": target_column,
        "model_name": "Random Forest Classifier",
        "version": 2
    }

    joblib.dump(
        model_package,
        temporary_path
    )

    temporary_path.replace(model_path)

    predictions = final_model.predict(features)

    class_list = list(final_model.classes_)

    if 1 in class_list:

        probabilities = final_model.predict_proba(
            features
        )[:, class_list.index(1)]

    else:

        probabilities = np.zeros(len(features))

    result = build_prediction_result(
        frame.loc[features.index],
        predictions,
        probabilities,
        "training",
        metrics,
        len(x_train),
        len(x_test)
    )

    result["potable_count"] = int(
        np.sum(predictions == 1)
    )

    result["not_potable_count"] = int(
        np.sum(predictions == 0)
    )

    with get_db() as connection:

        connection.execute(
            """
            INSERT INTO user_models (
                user_id,
                model_path,
                model_name,
                training_report_id,
                trained_at
            )
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)

            ON CONFLICT(user_id)
            DO UPDATE SET
                model_path = excluded.model_path,
                model_name = excluded.model_name,
                training_report_id = excluded.training_report_id,
                trained_at = CURRENT_TIMESTAMP
            """,
            (
                user_id,
                str(model_path),
                "Random Forest Classifier",
                report_id
            )
        )

    return result


# ============================================================
# CHART DATA
# ============================================================

def build_chart_data(frame, parameter_statistics, result):

    distributions = {}

    missing_labels = []

    missing_counts = []

    missing_percentages = []

    for column in parameter_statistics:

        if column not in frame.columns:
            continue

        values = pd.to_numeric(
            frame[column],
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if values.empty:
            continue

        counts, edges = np.histogram(
            values,
            bins=min(
                10,
                max(1, int(values.nunique()))
            )
        )

        distributions[str(column)] = {
            "labels": [
                f"{edges[i]:.2f} - {edges[i + 1]:.2f}"
                for i in range(len(edges) - 1)
            ],

            "values": [
                int(value)
                for value in counts
            ]
        }

        missing = int(
            pd.to_numeric(
                frame[column],
                errors="coerce"
            ).isna().sum()
        )

        missing_labels.append(str(column))

        missing_counts.append(missing)

        missing_percentages.append(
            round(
                missing / max(len(frame), 1) * 100,
                2
            )
        )

    correlation_columns = [
        column
        for column in parameter_statistics
        if column in frame.columns
    ][:15]

    correlation_matrix = []

    if len(correlation_columns) >= 2:

        numeric_frame = frame[
            correlation_columns
        ].apply(
            pd.to_numeric,
            errors="coerce"
        )

        correlation = numeric_frame.corr()

        for row_name in correlation_columns:

            row_values = []

            for column_name in correlation_columns:

                value = correlation.loc[
                    row_name,
                    column_name
                ]

                row_values.append(
                    round(float(value), 3)
                    if pd.notna(value)
                    else None
                )

            correlation_matrix.append(row_values)

    prediction_distribution = None

    if (
        result.get("ml_status") == "completed"
        and result.get("potable_count") is not None
        and result.get("not_potable_count") is not None
    ):

        prediction_distribution = {
            "labels": [
                "Predicted potable",
                "Predicted not potable"
            ],

            "values": [
                int(result["potable_count"]),
                int(result["not_potable_count"])
            ]
        }

    return {
        "parameter_names": list(distributions.keys()),

        "parameter_distributions": distributions,

        "missing_values": {
            "labels": missing_labels,
            "counts": missing_counts,
            "percentages": missing_percentages
        },

        "correlation": {
            "labels": [
                str(column)
                for column in correlation_columns
            ],
            "matrix": correlation_matrix
        },

        "prediction_distribution": prediction_distribution
    }


# ============================================================
# LOCAL FALLBACK AI REPORT
# ============================================================

def build_local_fallback_report(result, health_assessment):

    result = result if isinstance(result, dict) else {}

    health_assessment = (
        health_assessment
        if isinstance(health_assessment, dict)
        else {}
    )

    lines = [
        "# AquaSense Water Quality Analysis Report",
        "",
        "**Report type:** Local Python-based analysis",
        "",
        "This report uses calculated dataset statistics and "
        "the available scientific screening assessment.",
        "",
        "## 1. Dataset Overview",
        "",
        f"- Records: {result.get('total_records', 'Not available')}",
        f"- Columns: {result.get('total_columns', 'Not available')}",
        f"- Analysis mode: {result.get('mode', 'Not available')}",
        f"- Machine learning status: {result.get('ml_status', 'Not available')}",
        f"- Missing values: {result.get('total_missing', 'Not available')}",
        "",
        "## 2. Detected Dataset Columns",
        ""
    ]

    column_profiles = result.get(
        "column_profiles",
        {}
    )

    if isinstance(column_profiles, dict):

        for column, profile in column_profiles.items():

            if isinstance(profile, dict):

                lines.append(
                    f"- **{column}:** "
                    f"{profile.get('data_type', 'unknown')}"
                )

    lines.extend([
        "",
        "## 3. Measurement Statistics",
        ""
    ])

    statistics = result.get(
        "parameter_statistics",
        {}
    )

    units = result.get(
        "parameter_units",
        {}
    )

    if isinstance(statistics, dict) and statistics:

        for parameter, values in statistics.items():

            if not isinstance(values, dict):
                continue

            unit = units.get(parameter) or "Not supplied"

            lines.extend([
                "",
                f"### {parameter}",
                f"- Unit: {unit}",
                f"- Valid count: {values.get('count')}",
                f"- Missing values: {values.get('missing')}",
                f"- Minimum: {values.get('minimum')}",
                f"- Maximum: {values.get('maximum')}",
                f"- Mean: {values.get('mean')}",
                f"- Median: {values.get('median')}",
                f"- Standard deviation: {values.get('std')}",
                f"- Outliers: {values.get('outlier_count')}"
            ])

    else:

        lines.append(
            "No numeric measurement statistics were available."
        )

    lines.extend([
        "",
        "## 4. Categorical Analysis",
        ""
    ])

    categorical = result.get(
        "categorical_statistics",
        {}
    )

    if isinstance(categorical, dict):

        for column, details in categorical.items():

            lines.append(
                f"### {column}"
            )

            lines.append(
                f"- Unique values: {details.get('unique_values')}"
            )

            for item in details.get("top_values", [])[:10]:

                lines.append(
                    f"- {item.get('value')}: "
                    f"{item.get('count')} records"
                )

    lines.extend([
        "",
        "## 5. Geographic Information",
        ""
    ])

    geographic = result.get(
        "geographic_summary",
        {}
    )

    if isinstance(geographic, dict):

        location_fields = geographic.get(
            "location_fields",
            {}
        )

        for column, details in location_fields.items():

            lines.append(
                f"- {column}: "
                f"{details.get('unique_locations')} unique locations"
            )

        coordinates = geographic.get(
            "coordinates",
            {}
        )

        for column, details in coordinates.items():

            lines.append(
                f"- {column}: range "
                f"{details.get('minimum')} to "
                f"{details.get('maximum')}"
            )

    lines.extend([
        "",
        "## 6. Health Assessment",
        "",
        f"- Overall status: "
        f"{health_assessment.get('overall_status', 'Undetermined')}",
        ""
    ])

    health_parameters = (
        health_assessment.get("parameters")
        or health_assessment.get("parameter_assessments")
        or []
    )

    if isinstance(health_parameters, dict):

        normalized_health_parameters = []

        for key, value in health_parameters.items():

            if isinstance(value, dict):
                item = dict(value)
            else:
                item = {"assessment": value}

            item["parameter"] = key
            normalized_health_parameters.append(item)

        health_parameters = normalized_health_parameters

    if isinstance(health_parameters, list):

        for item in health_parameters:

            if not isinstance(item, dict):
                continue

            lines.append(
                f"### {item.get('parameter', item.get('name', 'Parameter'))}"
            )

            for key, value in item.items():

                if key in ("parameter", "name"):
                    continue

                if value is not None:
                    lines.append(f"- {key}: {value}")

    lines.extend([
        "",
        "## 7. Data Quality",
        ""
    ])

    quality = result.get(
        "data_quality",
        {}
    )

    if isinstance(quality, dict):

        for key, value in quality.items():

            lines.append(
                f"- {key}: {value}"
            )

    lines.extend([
        "",
        "## 8. Recommendations",
        "",
        "- Verify measurement units before applying standards.",
        "- Review missing values and unusual measurements.",
        "- Use official reference standards only for recognized parameters.",
        "- Arrange suitable laboratory testing where necessary.",
        "",
        "## 9. Conclusion",
        "",
        "This report summarizes the uploaded dataset and the "
        "calculations available in AquaSense.",
        "",
        "Unknown numeric columns are not automatically assigned "
        "water-quality standards.",
        "",
        "This report is not a laboratory certificate or formal "
        "drinking-water safety certification."
    ])

    return {
        "status": "fallback",
        "provider": "aquasense_local",
        "model": "AquaSense Local Research Engine",
        "research_performed": False,
        "live_web_research": False,
        "report_markdown": "\n".join(lines),
        "citations": [],
        "sources": [],
        "source_count": 0,
        "generated_at": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime()
        ),
        "fallback_used": True
    }


# ============================================================
# AI REPORT CACHE
# ============================================================

def create_ai_cache_key(user_id, result, health_assessment):

    payload = dumps_json({
        "user_id": user_id,
        "result": result,
        "health_assessment": health_assessment
    })

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


def get_cached_ai_report(user_id, cache_key):

    current_time = int(time.time())

    with get_db() as connection:

        row = connection.execute(
            """
            SELECT report_json
            FROM ai_report_cache
            WHERE cache_key = ?
              AND user_id = ?
              AND expires_at > ?
            """,
            (
                cache_key,
                user_id,
                current_time
            )
        ).fetchone()

    if not row:
        return None

    try:
        return json.loads(row["report_json"])

    except (TypeError, json.JSONDecodeError):
        app.logger.exception(
            "Cached AI report JSON is invalid"
        )

        return None


def save_ai_report_cache(
    user_id,
    cache_key,
    ai_report,
    ttl_seconds=86400
):

    current_time = int(time.time())

    expiry_time = current_time + int(ttl_seconds)

    with get_db() as connection:

        connection.execute(
            """
            INSERT INTO ai_report_cache (
                cache_key,
                user_id,
                report_json,
                created_at,
                expires_at
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(cache_key)
            DO UPDATE SET
                report_json = excluded.report_json,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at
            """,
            (
                cache_key,
                user_id,
                dumps_json(ai_report),
                current_time,
                expiry_time
            )
        )


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    if "user_id" in session:
        return redirect(url_for("dashboard"))

    return render_template("index.html")


# ============================================================
# REGISTER
# ============================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        user_category = request.form.get(
            "user_category",
            ""
        ).strip()

        purpose = request.form.get(
            "purpose",
            ""
        ).strip()

        purpose_details = request.form.get(
            "purpose_details",
            ""
        ).strip()

        if not name or not email or not password:

            flash(
                "Please complete all required fields.",
                "danger"
            )

        elif len(password) < 8:

            flash(
                "Password must contain at least 8 characters.",
                "danger"
            )

        else:

            try:

                with get_db() as connection:

                    connection.execute(
                        """
                        INSERT INTO users (
                            name,
                            email,
                            password_hash,
                            user_category,
                            purpose,
                            purpose_details
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            name,
                            email,
                            generate_password_hash(password),
                            user_category or None,
                            purpose or None,
                            purpose_details or None
                        )
                    )

                flash(
                    "Account created successfully. Please log in.",
                    "success"
                )

                return redirect(url_for("login"))

            except sqlite3.IntegrityError:

                flash(
                    "This email is already registered.",
                    "danger"
                )

    return render_template("register.html")


# ============================================================
# LOGIN
# ============================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        with get_db() as connection:

            user = connection.execute(
                "SELECT * FROM users WHERE email = ?",
                (email,)
            ).fetchone()

        if user and check_password_hash(
            user["password_hash"],
            password
        ):

            session.clear()

            session["user_id"] = user["id"]

            session["user_name"] = user["name"]

            return redirect(url_for("dashboard"))

        flash(
            "Invalid email or password.",
            "danger"
        )

    return render_template("login.html")


# ============================================================
# LOGOUT
# ============================================================

@app.route("/logout")
@login_required
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(url_for("home"))


# ============================================================
# DASHBOARD
# ============================================================

@app.route("/dashboard")
@login_required
def dashboard():

    user_id = session["user_id"]

    with get_db() as connection:

        user = connection.execute(
            """
            SELECT name, email, user_category, purpose
            FROM users
            WHERE id = ?
            """,
            (user_id,)
        ).fetchone()

        if user is None:

            session.clear()

            return redirect(url_for("login"))

        rows = connection.execute(
            """
            SELECT
                id,
                original_filename,
                status,
                created_at,
                result_json,
                ai_report_json
            FROM reports
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 5
            """,
            (user_id,)
        ).fetchall()

        total_uploads = connection.execute(
            """
            SELECT COUNT(*)
            FROM reports
            WHERE user_id = ?
            """,
            (user_id,)
        ).fetchone()[0]

    reports = [
        dict(row) | {
            "filename": row["original_filename"]
        }
        for row in rows
    ]

    latest_result = None

    latest_report_id = None

    latest_ai_report = None

    for row in rows:

        if not row["result_json"]:
            continue

        try:

            latest_result = json.loads(
                row["result_json"]
            )

            latest_report_id = row["id"]

            if row["ai_report_json"]:

                latest_ai_report = json.loads(
                    row["ai_report_json"]
                )

            break

        except (TypeError, json.JSONDecodeError):

            app.logger.warning(
                "Could not parse saved report %s",
                row["id"]
            )

    return render_template(
        "dashboard.html",
        user=user,
        reports=reports,
        total_uploads=total_uploads,
        latest_result=latest_result,
        latest_report_id=latest_report_id,
        latest_ai_report=latest_ai_report
    )


# ============================================================
# ENVIRONMENT
# ============================================================

@app.route("/environment")
@login_required
def environment():

    return render_template("environment.html")


# ============================================================
# CSV UPLOAD AND ANALYSIS
# ============================================================

@app.route("/upload", methods=["POST"])
@login_required
def upload():

    uploaded = (
        request.files.get("dataset")
        or request.files.get("file")
    )

    if not uploaded or not uploaded.filename:

        flash(
            "Please select a CSV file.",
            "danger"
        )

        return redirect(url_for("dashboard"))

    if not allowed_file(uploaded.filename):

        flash(
            "Only CSV files are allowed.",
            "danger"
        )

        return redirect(url_for("dashboard"))

    original_filename = (
        secure_filename(uploaded.filename)
        or "dataset.csv"
    )

    user_id = session["user_id"]

    user_folder = (
        Path(app.config["UPLOAD_FOLDER"])
        / str(user_id)
    )

    user_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    stored_filename = str(uuid.uuid4()) + ".csv"

    save_path = user_folder / stored_filename

    report_id = None

    try:

        uploaded.save(save_path)

        uploaded_frame = pd.read_csv(
            save_path,
            low_memory=False
        )

        if uploaded_frame.empty:
            raise ValueError(
                "The uploaded CSV contains no records."
            )

        if len(uploaded_frame.columns) < 1:
            raise ValueError(
                "The uploaded CSV contains no columns."
            )

        with get_db() as connection:

            cursor = connection.execute(
                """
                INSERT INTO reports (
                    user_id,
                    original_filename,
                    stored_filename,
                    status
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    user_id,
                    original_filename,
                    stored_filename,
                    "Processing"
                )
            )

            report_id = cursor.lastrowid

        # ----------------------------------------------------
        # 1. Dynamic analysis is always performed.
        # ----------------------------------------------------

        dynamic_result = build_dynamic_result(
            uploaded_frame
        )

        result = dynamic_result

        # ----------------------------------------------------
        # 2. Optional supervised machine learning.
        # ----------------------------------------------------

        try:

            ml_result = analyze_csv(
                save_path,
                user_id,
                report_id
            )

            if ml_result.get("ml_status") == "completed":

                # Keep all dynamic dataset details.
                result.update(ml_result)

                result["column_profiles"] = (
                    dynamic_result["column_profiles"]
                )

                result["column_types"] = (
                    dynamic_result["column_types"]
                )

                result["categorical_statistics"] = (
                    dynamic_result["categorical_statistics"]
                )

                result["geographic_summary"] = (
                    dynamic_result["geographic_summary"]
                )

                result["dataset_summary"] = (
                    dynamic_result["dataset_summary"]
                )

            else:

                result["ml_status"] = "skipped"

                result["ml_message"] = (
                    ml_result.get("ml_message")
                    or "Supervised machine learning was not performed."
                )

        except Exception:

            app.logger.exception(
                "Machine learning workflow failed"
            )

            result["ml_status"] = "skipped"

            result["ml_message"] = (
                "Machine learning could not be completed. "
                "Dynamic dataset analysis is still available."
            )

        # ----------------------------------------------------
        # 3. Charts.
        # ----------------------------------------------------

        result["chart_data"] = build_chart_data(
            uploaded_frame,
            result.get("parameter_statistics", {}),
            result
        )

        # ----------------------------------------------------
        # 4. Scientific health assessment.
        # ----------------------------------------------------

        try:

            health_assessment = build_health_assessment(
                uploaded_frame
            )

        except Exception:

            app.logger.exception(
                "Scientific health assessment failed"
            )

            health_assessment = {
                "status": "unavailable",
                "overall_status": "undetermined",
                "summary": {},
                "parameters": [],
                "error": (
                    "The health assessment could not be completed."
                ),
                "disclaimer": (
                    "Automated screening is not a laboratory test "
                    "or drinking-water certification."
                )
            }

        result["health_assessment"] = health_assessment

        # ----------------------------------------------------
        # 5. AI report generation.
        # ----------------------------------------------------

        ai_report = None

        ai_error = None

        cache_key = create_ai_cache_key(
            user_id,
            result,
            health_assessment
        )

        try:

            ai_report = get_cached_ai_report(
                user_id,
                cache_key
            )

            if ai_report is None:

                ai_report = generate_ai_report(
                    result,
                    health_assessment
                )

                if not isinstance(ai_report, dict):

                    raise RuntimeError(
                        "AI returned an invalid report structure."
                    )

                if ai_report.get("status") != "success":

                    ai_error = ai_report.get(
                        "error",
                        "AI research could not be completed."
                    )

                    if not ai_report.get("report_markdown"):

                        ai_report = build_local_fallback_report(
                            result,
                            health_assessment
                        )

                save_ai_report_cache(
                    user_id,
                    cache_key,
                    ai_report
                )

        except Exception as error:

            app.logger.exception(
                "AI interpretation failed"
            )

            ai_error = str(error)

            ai_report = build_local_fallback_report(
                result,
                health_assessment
            )

        # ----------------------------------------------------
        # 6. Save results.
        # ----------------------------------------------------

        with get_db() as connection:

            connection.execute(
                """
                UPDATE reports
                SET status = ?,
                    result_json = ?,
                    ai_report_json = ?
                WHERE id = ?
                  AND user_id = ?
                """,
                (
                    "Analysis completed",
                    dumps_json(result),
                    dumps_json(ai_report),
                    report_id,
                    user_id
                )
            )

        if ai_error:

            flash(
                "Dataset analysis completed. The AI report "
                "used the available local fallback.",
                "warning"
            )

        else:

            flash(
                "Dataset analysed successfully. Your report is ready.",
                "success"
            )

    except Exception as error:

        app.logger.exception(
            "Dataset analysis failed"
        )

        if report_id is not None:

            with get_db() as connection:

                connection.execute(
                    """
                    UPDATE reports
                    SET status = ?
                    WHERE id = ?
                      AND user_id = ?
                    """,
                    (
                        "Failed",
                        report_id,
                        user_id
                    )
                )

        flash(
            "Analysis failed: " + str(error),
            "danger"
        )

    finally:

        # Keep uploaded CSV files for report reproducibility.
        # They can be deleted later through a retention policy.

        pass

    return redirect(url_for("dashboard"))


# ============================================================
# GOVERNMENT DATA API
# ============================================================

@app.route("/api/government-data", methods=["POST"])
@login_required
def government_data_api():

    if not GOVERNMENT_DATA_AVAILABLE:

        return jsonify({
            "status": "unavailable",
            "message": (
                "Government data dependencies are unavailable."
            )
        }), 503

    payload = request.get_json(silent=True) or {}

    state = str(
        payload.get("state", "")
    ).strip()

    parameter = str(
        payload.get("parameter", "")
    ).strip()

    location_level = str(
        payload.get("location_level", "state")
    ).strip().lower()

    location_value = str(
        payload.get("location_value", "")
    ).strip() or None

    if not state or not parameter:

        return jsonify({
            "status": "error",
            "message": "State and parameter are required."
        }), 400

    if location_level not in (
        "state",
        "district",
        "block",
        "village"
    ):

        return jsonify({
            "status": "error",
            "message": "Invalid location level."
        }), 400

    try:

        government_result = fetch_cgwb_groundwater(
            state=state,
            max_states=1
        )

        government_frame = government_result["data"]

        if location_level not in government_frame.columns:

            return jsonify({
                "status": "not_available",
                "message": (
                    f"Government data does not contain "
                    f"the {location_level} field."
                ),
                "source_metadata": make_json_safe(
                    government_result["source_metadata"]
                )
            }), 404

        if location_value:

            government_frame = government_frame[
                government_frame[location_level]
                .astype(str)
                .str.casefold()
                == location_value.casefold()
            ]

        if government_frame.empty:

            return jsonify({
                "status": "no_matching_records",
                "message": (
                    "No historical government observations "
                    "matched the requested location."
                )
            }), 404

        report_id = payload.get("report_id")

        if not report_id:

            return jsonify({
                "status": "error",
                "message": (
                    "Provide a report_id belonging to your account."
                )
            }), 400

        with get_db() as connection:

            report_row = connection.execute(
                """
                SELECT result_json
                FROM reports
                WHERE id = ?
                  AND user_id = ?
                """,
                (
                    report_id,
                    session["user_id"]
                )
            ).fetchone()

        if not report_row or not report_row["result_json"]:

            return jsonify({
                "status": "error",
                "message": "Completed report not found."
            }), 404

        report_result = json.loads(
            report_row["result_json"]
        )

        statistics = report_result.get(
            "parameter_statistics",
            {}
        )

        if parameter not in statistics:

            return jsonify({
                "status": "parameter_not_found",
                "message": (
                    "The selected parameter is not present "
                    "in the uploaded report."
                )
            }), 404

        comparison = compare_uploaded_parameter(
            statistics[parameter],
            parameter,
            government_frame,
            location_level=location_level,
            location_value=location_value
        )

        return jsonify({
            "status": "success",
            "comparison": make_json_safe(comparison),
            "source_metadata": make_json_safe(
                government_result["source_metadata"]
            ),
            "errors": make_json_safe(
                government_result.get("errors", [])
            ),
            "warning": (
                "Historical manual groundwater observations are "
                "not live measurements. Verify units, sample type "
                "and observation dates before interpreting differences."
            )
        })

    except Exception:

        app.logger.exception(
            "Optional government-data request failed"
        )

        return jsonify({
            "status": "error",
            "message": (
                "Government data could not be retrieved. "
                "Check network access and official portal availability."
            )
        }), 502


# ============================================================
# ANALYSIS HISTORY
# ============================================================

@app.route("/history")
@login_required
def history():

    with get_db() as connection:

        rows = connection.execute(
            """
            SELECT
                id,
                original_filename,
                status,
                created_at
            FROM reports
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (session["user_id"],)
        ).fetchall()

    reports = [
        dict(row) | {
            "filename": row["original_filename"]
        }
        for row in rows
    ]

    return render_template(
        "history.html",
        reports=reports
    )


# ============================================================
# INDIVIDUAL REPORT
# ============================================================

@app.route("/report/<int:report_id>")
@login_required
def report(report_id):

    with get_db() as connection:

        row = connection.execute(
            """
            SELECT *
            FROM reports
            WHERE id = ?
              AND user_id = ?
            """,
            (
                report_id,
                session["user_id"]
            )
        ).fetchone()

    if row is None:
        abort(404)

    if not row["result_json"]:

        flash(
            "This upload does not have a completed report.",
            "warning"
        )

        return redirect(url_for("history"))

    report_data = dict(row)

    report_data["filename"] = row["original_filename"]

    try:

        result = json.loads(
            row["result_json"]
        )

    except (TypeError, json.JSONDecodeError):

        app.logger.exception(
            "Saved result JSON is invalid"
        )

        abort(500)

    ai_report = None

    if row["ai_report_json"]:

        try:

            ai_report = json.loads(
                row["ai_report_json"]
            )

        except (TypeError, json.JSONDecodeError):

            app.logger.exception(
                "Saved AI report JSON is invalid"
            )

    return render_template(
        "report.html",
        report=report_data,
        result=result,
        ai_report=ai_report
    )


# ============================================================
# DELETE REPORT
# ============================================================

@app.route(
    "/delete-report/<int:report_id>",
    methods=["POST"]
)
@login_required
def delete_report(report_id):

    user_id = session.get("user_id")

    try:

        with get_db() as connection:

            row = connection.execute(
                """
                SELECT stored_filename
                FROM reports
                WHERE id = ?
                  AND user_id = ?
                """,
                (
                    report_id,
                    user_id
                )
            ).fetchone()

            cursor = connection.execute(
                """
                DELETE FROM reports
                WHERE id = ?
                  AND user_id = ?
                """,
                (
                    report_id,
                    user_id
                )
            )

            if cursor.rowcount > 0:

                # Remove the stored CSV belonging to this report.
                if row and row["stored_filename"]:

                    csv_path = (
                        Path(app.config["UPLOAD_FOLDER"])
                        / str(user_id)
                        / row["stored_filename"]
                    )

                    if csv_path.is_file():
                        csv_path.unlink()

                flash(
                    "Report deleted successfully.",
                    "success"
                )

            else:

                flash(
                    "Report not found or you do not have permission to delete it.",
                    "error"
                )

    except Exception:

        app.logger.exception(
            "Failed to delete report"
        )

        flash(
            "Unable to delete the report. Please try again.",
            "error"
        )

    return redirect(url_for("history"))


# ============================================================
# FILE SIZE ERROR
# ============================================================

@app.errorhandler(413)
def file_too_large(error):

    flash(
        "File is too large. Maximum allowed size is 20 MB.",
        "danger"
    )

    return redirect(url_for("dashboard"))


# ============================================================
# APPLICATION START
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
