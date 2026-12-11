
"""
AquaSense Dynamic CSV Intelligence Engine
==========================================

Analyzes CSV datasets with different and changing column structures.

Features:
- Profiles EVERY column in the uploaded dataset.
- Detects numeric, categorical, date, boolean and text columns.
- Identifies possible IDs, locations, coordinates and target columns.
- Calculates descriptive statistics and missing-value information.
- Detects outliers in numeric columns.
- Analyzes categorical distributions.
- Calculates correlations between suitable measurement columns.
- Generates location-based summaries.
- Generates date-based trends.
- Preserves compatibility with the existing AquaSense app.

Main function:
    analyze_dynamic_dataset(df)

Important:
    This engine does not assume that every CSV contains the
    same nine water-quality parameters.

    Unknown numeric columns are analyzed statistically, but
    are NOT automatically assigned water-quality standards.
"""

import re
import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

MAX_CATEGORY_VALUES = 20
MAX_CORRELATIONS = 100
MIN_NUMERIC_RATIO = 0.70
MIN_DATE_RATIO = 0.70
MIN_CORRELATION_RECORDS = 3


# ============================================================
# COLUMN ALIASES
# ============================================================

LOCATION_ALIASES = {
    "state": [
        "state",
        "state_name",
        "province",
        "region",
        "state_name_english"
    ],
    "district": [
        "district",
        "district_name"
    ],
    "block": [
        "block",
        "taluk",
        "taluka",
        "tehsil",
        "sub_district",
        "subdistrict",
        "mandal"
    ],
    "village": [
        "village",
        "village_name",
        "gram_panchayat",
        "panchayat",
        "locality"
    ],
    "station": [
        "station",
        "station_name",
        "station_id",
        "monitoring_station",
        "sampling_station",
        "site",
        "site_name"
    ],
    "river": [
        "river",
        "river_name",
        "tributary",
        "subtributary",
        "sub_subtributary",
        "local_river"
    ],
    "basin": [
        "basin",
        "river_basin",
        "watershed",
        "catchment"
    ],
    "source": [
        "water_source",
        "source_type",
        "source",
        "sample_source"
    ],
    "agency": [
        "agency",
        "department",
        "organization",
        "organisation",
        "data_provider"
    ]
}


DATE_ALIASES = [
    "date",
    "sample_date",
    "collection_date",
    "sampling_date",
    "test_date",
    "created_at",
    "updated_at",
    "date_of_collection",
    "date_of_sampling",
    "data_acquisition_time",
    "timestamp",
    "datetime",
    "time_stamp",
    "observation_date",
    "recorded_at"
]


TARGET_ALIASES = [
    "potability",
    "potable",
    "target",
    "label",
    "class",
    "water_quality_class",
    "quality_class",
    "quality_label",
    "prediction",
    "status",
    "contamination_status"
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
    "s_no",
    "sl_no",
    "slno",
    "row_id",
    "record_number",
    "sample_number",
    "observation_id"
]


LATITUDE_ALIASES = [
    "latitude",
    "lat",
    "gps_latitude",
    "decimal_latitude",
    "y_coordinate"
]


LONGITUDE_ALIASES = [
    "longitude",
    "long",
    "lon",
    "lng",
    "gps_longitude",
    "decimal_longitude",
    "x_coordinate"
]


NON_PARAMETER_COLUMNS = {
    "latitude",
    "longitude",
    "lat",
    "lon",
    "long",
    "lng",
    "gps_latitude",
    "gps_longitude",
    "decimal_latitude",
    "decimal_longitude",
    "year",
    "month",
    "day",
    "week",
    "pincode",
    "pin_code",
    "postal_code",
    "zip_code",
    "age",
    "serial_no",
    "serial_number",
    "slno",
    "sl_no",
    "s_no",
    "row_id",
    "record_id",
    "sample_id",
    "_id"
}


# ============================================================
# UNIT DETECTION
# ============================================================

UNIT_PATTERN = re.compile(
    r"""
    (?:\(|\[|\s)
    \s*
    (
        mg\s*/\s*l\s+as\s+(?:no3|n|caco3|cl2)
        |
        ug\s*/\s*l\s+as\s+(?:no3|n|caco3|cl2)
        |
        µg\s*/\s*l\s+as\s+(?:no3|n|caco3|cl2)
        |
        μg\s*/\s*l\s+as\s+(?:no3|n|caco3|cl2)
        |
        mg\s*/\s*l
        |
        ug\s*/\s*l
        |
        µg\s*/\s*l
        |
        μg\s*/\s*l
        |
        ppm
        |
        ppb
        |
        ntu
        |
        ms\s*/\s*cm
        |
        us\s*/\s*cm
        |
        µs\s*/\s*cm
        |
        μs\s*/\s*cm
        |
        cfu\s*/\s*100\s*ml
        |
        mpn\s*/\s*100\s*ml
        |
        degrees?\s*c
        |
        °\s*c
        |
        percent
        |
        %
        |
        mg\s*/\s*kg
        |
        g\s*/\s*l
        |
        kg\s*/\s*m3
        |
        m\s*/\s*s
        |
        mm
        |
        cm
        |
        meters?
        |
        metres?
    )
    """,
    re.IGNORECASE | re.VERBOSE
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalize_column_name(name):
    """
    Normalize a column name for matching.

    Example:
        'State LGD Code' -> 'state_lgd_code'
        'Manual Daily Suspended Sediments (g/L)'
        -> 'manual_daily_suspended_sediments_g_l'
    """

    value = str(name).strip().lower()

    value = re.sub(r"[^a-z0-9]+", "_", value)

    value = re.sub(r"_+", "_", value)

    return value.strip("_")


def safe_float(value):
    """Convert a value into a JSON-safe float."""

    try:
        number = float(value)

        if not math.isfinite(number):
            return None

        return number

    except (TypeError, ValueError, OverflowError):
        return None


def safe_int(value):
    """Convert a value into a JSON-safe integer."""

    try:
        if pd.isna(value):
            return None

        return int(value)

    except (TypeError, ValueError, OverflowError):
        return None


def safe_value(value):
    """Convert Pandas and NumPy values into JSON-safe values."""

    if value is None:
        return None

    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        return safe_float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    if isinstance(value, (np.datetime64,)):
        try:
            return pd.Timestamp(value).isoformat()
        except Exception:
            return str(value)

    if isinstance(value, (int, float)):
        if isinstance(value, float):
            return safe_float(value)

        return int(value)

    if isinstance(value, (str, bool)):
        return value

    return str(value)


def safe_column_values(series, limit=MAX_CATEGORY_VALUES):
    """Return a safe list of example values."""

    values = []

    for value in series.dropna().head(limit):
        converted = safe_value(value)

        if converted is not None:
            values.append(converted)

    return values


def find_matching_alias(column_name, aliases):
    """Check whether a normalized column matches an alias."""

    normalized = normalize_column_name(column_name)

    return normalized in {
        normalize_column_name(alias)
        for alias in aliases
    }


def detect_unit(column_name):
    """Detect a measurement unit from the column name."""

    match = UNIT_PATTERN.search(str(column_name))

    if match:
        return re.sub(r"\s+", "", match.group(1)).lower()

    return None


# ============================================================
# METADATA DETECTION
# ============================================================

def find_metadata_columns(df):
    """
    Identify metadata columns without removing them from analysis.

    All detected metadata columns remain available in column_profiles.
    """

    metadata = {
        "location_columns": {},
        "date_columns": [],
        "target_columns": [],
        "id_columns": [],
        "latitude_columns": [],
        "longitude_columns": [],
        "metadata_columns": []
    }

    for column in df.columns:

        normalized = normalize_column_name(column)

        matched_location = False

        for location_type, aliases in LOCATION_ALIASES.items():

            if find_matching_alias(normalized, aliases):

                metadata["location_columns"].setdefault(
                    location_type,
                    []
                )

                metadata["location_columns"][location_type].append(
                    column
                )

                matched_location = True

                break

        if matched_location:
            metadata["metadata_columns"].append(column)
            continue

        if find_matching_alias(normalized, DATE_ALIASES):

            metadata["date_columns"].append(column)
            metadata["metadata_columns"].append(column)
            continue

        if find_matching_alias(normalized, TARGET_ALIASES):

            metadata["target_columns"].append(column)
            metadata["metadata_columns"].append(column)
            continue

        if find_matching_alias(normalized, ID_ALIASES):

            metadata["id_columns"].append(column)
            metadata["metadata_columns"].append(column)
            continue

        if normalized in LATITUDE_ALIASES:

            metadata["latitude_columns"].append(column)
            metadata["metadata_columns"].append(column)
            continue

        if normalized in LONGITUDE_ALIASES:

            metadata["longitude_columns"].append(column)
            metadata["metadata_columns"].append(column)
            continue

    return metadata


# ============================================================
# NUMERIC CONVERSION AND DETECTION
# ============================================================

def convert_series_to_numeric(series):
    """
    Convert a series to numeric values.

    Handles:
    - Ordinary numeric values
    - Numeric strings
    - Commas in numbers
    - Whitespace
    - Common missing-value strings
    """

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = series.astype("string").str.strip()

    cleaned = cleaned.replace(
        {
            "": pd.NA,
            "NA": pd.NA,
            "N/A": pd.NA,
            "na": pd.NA,
            "n/a": pd.NA,
            "null": pd.NA,
            "NULL": pd.NA,
            "None": pd.NA,
            "none": pd.NA,
            "-": pd.NA,
            "--": pd.NA
        }
    )

    cleaned = cleaned.str.replace(",", "", regex=False)

    return pd.to_numeric(cleaned, errors="coerce")


def numeric_detection_ratio(series):
    """Calculate the percentage of non-empty values that are numeric."""

    non_empty = series.dropna()

    if len(non_empty) == 0:
        return 0.0

    converted = convert_series_to_numeric(non_empty)

    return float(converted.notna().sum() / len(non_empty))


def discover_numeric_columns(df):
    """Discover all columns that contain predominantly numeric values."""

    numeric_columns = []
    numeric_data = {}

    for column in df.columns:

        converted = convert_series_to_numeric(df[column])

        valid_original = int(df[column].notna().sum())
        valid_numeric = int(converted.notna().sum())

        if valid_original == 0:
            continue

        ratio = valid_numeric / valid_original

        if (
            pd.api.types.is_numeric_dtype(df[column])
            or ratio >= MIN_NUMERIC_RATIO
        ):

            numeric_columns.append(column)

            numeric_data[column] = converted.replace(
                [np.inf, -np.inf],
                np.nan
            )

    return numeric_columns, numeric_data



def is_identifier_column(column_name, series):
    """
    Identify genuine ID columns.

    Important:
    A numeric measurement must not be classified as an ID
    merely because its values are mostly unique.
    """

    normalized = normalize_column_name(column_name)

    # Known identifier names
    if normalized in NON_PARAMETER_COLUMNS:
        return True

    if find_matching_alias(normalized, ID_ALIASES):
        return True

    # Explicit identifier naming patterns
    identifier_patterns = (
        normalized.endswith("_id"),
        normalized.startswith("id_"),
        "serial" in normalized,
        "registration_number" in normalized,
        "record_number" in normalized,
        "sample_number" in normalized,
        "reference_number" in normalized
    )

    if any(identifier_patterns):
        return True

    # Do not classify a column as an ID based only on
    # its uniqueness ratio. Continuous measurements can
    # legitimately have unique values in every row.

    return False




def is_coordinate_column(column_name):
    """
    Return True when a column name represents latitude or longitude.

    Coordinate columns are metadata, not water-quality measurements.
    Matching uses the aliases already defined near the top of this module.
    """
    normalized = normalize_column_name(column_name)

    return (
        normalized in {
            normalize_column_name(alias)
            for alias in LATITUDE_ALIASES + LONGITUDE_ALIASES
        }
        or normalized in {"x_coordinate", "y_coordinate"}
    )


def discover_numeric_parameters(df, metadata):
    """
    Discover suitable numeric measurement candidates.

    This function intentionally separates:
    - All numeric columns
    - Numeric measurement candidates
    - Numeric metadata

    It does not assume that every numeric column is a water parameter.
    """

    all_numeric_columns, numeric_data = discover_numeric_columns(df)

    parameter_columns = []
    metadata_numeric_columns = []

    for column in all_numeric_columns:

        if is_identifier_column(column, df[column]):
            metadata_numeric_columns.append(column)
            continue

        if is_coordinate_column(column):
            metadata_numeric_columns.append(column)
            continue

        if column in metadata["date_columns"]:
            metadata_numeric_columns.append(column)
            continue

        if column in metadata["target_columns"]:
            metadata_numeric_columns.append(column)
            continue

        parameter_columns.append(column)

    return {
        "numeric_columns": all_numeric_columns,
        "parameter_columns": parameter_columns,
        "metadata_numeric_columns": metadata_numeric_columns,
        "numeric_data": numeric_data
    }


# ============================================================
# DATE DETECTION
# ============================================================

def parse_datetime_series(series):
    """Parse dates without raising errors for invalid values."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            return pd.to_datetime(
                series,
                errors="coerce",
                format="mixed"
            )

    except (TypeError, ValueError):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                return pd.to_datetime(
                    series,
                    errors="coerce"
                )
        except Exception:
            return pd.Series(
                pd.NaT,
                index=series.index
            )


def discover_date_columns(df, metadata):
    """Discover date columns using names and actual data."""

    date_columns = list(metadata["date_columns"])
    parsed_dates = {}

    for column in df.columns:

        if column in date_columns:
            parsed_dates[column] = parse_datetime_series(df[column])
            continue

        normalized = normalize_column_name(column)

        name_suggests_date = any(
            token in normalized
            for token in (
                "date",
                "time",
                "timestamp",
                "datetime"
            )
        )

        if not name_suggests_date:
            continue

        parsed = parse_datetime_series(df[column])

        valid_original = int(df[column].notna().sum())

        if valid_original == 0:
            continue

        ratio = int(parsed.notna().sum()) / valid_original

        if ratio >= MIN_DATE_RATIO:

            date_columns.append(column)
            parsed_dates[column] = parsed

    return list(dict.fromkeys(date_columns)), parsed_dates


# ============================================================
# COLUMN TYPE CLASSIFICATION
# ============================================================

def classify_column(column, series, numeric_columns, date_columns,
                    metadata):

    normalized = normalize_column_name(column)

    if series.notna().sum() == 0:
        return "empty"

    if column in date_columns:
        return "datetime"

    if column in metadata["target_columns"]:
        return "target_or_label"

    if column in metadata["id_columns"]:
        return "identifier"

    if column in metadata["latitude_columns"]:
        return "geographic_coordinate"

    if column in metadata["longitude_columns"]:
        return "geographic_coordinate"

    for aliases in LOCATION_ALIASES.values():
        if find_matching_alias(normalized, aliases):
            return "geographic_or_location_metadata"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if column in numeric_columns:

        if is_identifier_column(column, series):
            return "numeric_identifier"

        if is_coordinate_column(column):
            return "geographic_coordinate"

        return "numeric"

    non_null = series.dropna()

    if len(non_null) > 0:

        unique_count = int(non_null.nunique())

        if unique_count <= 2:
            return "categorical"

        if pd.api.types.is_numeric_dtype(series):
            return "numeric"

        return "categorical_or_text"

    return "unknown"


# ============================================================
# NUMERIC STATISTICS
# ============================================================

def calculate_parameter_statistics(df, parameter_columns,
                                   numeric_data=None):
    """
    Calculate descriptive statistics for numeric measurement columns.

    Backward-compatible function name retained for app.py.
    """

    statistics = {}

    if numeric_data is None:
        numeric_data = {}

    for column in parameter_columns:

        if column in numeric_data:
            series = numeric_data[column]
        else:
            series = convert_series_to_numeric(df[column])

        series = series.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        if len(series) == 0:
            continue

        q1 = safe_float(series.quantile(0.25))
        q3 = safe_float(series.quantile(0.75))

        iqr = None

        if q1 is not None and q3 is not None:
            iqr = q3 - q1

        outlier_count = 0

        if iqr is not None:

            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)

            outlier_count = int(
                (
                    (series < lower_bound)
                    | (series > upper_bound)
                ).sum()
            )

        count = int(len(series))

        statistics[column] = {
            "count": count,
            "missing": int(df[column].isna().sum()),
            "mean": safe_float(series.mean()),
            "median": safe_float(series.median()),
            "mode": (
                safe_value(series.mode().iloc[0])
                if not series.mode().empty
                else None
            ),
            "minimum": safe_float(series.min()),
            "maximum": safe_float(series.max()),
            "std": safe_float(series.std()),
            "variance": safe_float(series.var()),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "range": safe_float(series.max() - series.min()),
            "outlier_count": outlier_count,
            "outlier_percentage": safe_float(
                (outlier_count / count) * 100
            ),
            "unique_values": int(series.nunique()),
            "skewness": safe_float(series.skew()),
            "kurtosis": safe_float(series.kurtosis())
        }

    return statistics


# ============================================================
# CATEGORICAL STATISTICS
# ============================================================

def calculate_categorical_statistics(df, column_profiles):
    """Calculate frequency distributions for categorical columns."""

    results = {}

    for column, profile in column_profiles.items():

        column_type = profile["data_type"]

        if column_type not in (
            "categorical",
            "categorical_or_text",
            "target_or_label",
            "geographic_or_location_metadata",
            "identifier"
        ):
            continue

        series = df[column].dropna()

        if len(series) == 0:
            continue

        counts = series.astype(str).value_counts()

        top_values = []

        for value, count in counts.head(MAX_CATEGORY_VALUES).items():

            top_values.append({
                "value": str(value),
                "count": int(count),
                "percentage": safe_float(
                    (count / len(series)) * 100
                )
            })

        results[column] = {
            "count": int(len(series)),
            "unique_values": int(series.nunique()),
            "top_values": top_values,
            "most_common": (
                str(counts.index[0])
                if len(counts) > 0
                else None
            ),
            "cardinality": (
                "high"
                if series.nunique() > 100
                else "medium"
                if series.nunique() > 20
                else "low"
            )
        }

    return results


# ============================================================
# ALL-COLUMN PROFILES
# ============================================================

def build_column_profiles(df, numeric_columns, numeric_data,
                          date_columns, parsed_dates, metadata):
    """
    Build a profile for every column.

    No column is silently discarded.
    """

    profiles = {}

    for column in df.columns:

        series = df[column]

        column_type = classify_column(
            column,
            series,
            numeric_columns,
            date_columns,
            metadata
        )

        non_null = series.dropna()

        unique_count = int(non_null.nunique())

        missing_count = int(series.isna().sum())

        missing_percentage = (
            (missing_count / len(df)) * 100
            if len(df) > 0
            else 0
        )

        profile = {
            "column": str(column),
            "normalized_name": normalize_column_name(column),
            "data_type": column_type,
            "original_dtype": str(series.dtype),
            "total_count": int(len(series)),
            "non_null_count": int(series.notna().sum()),
            "missing_count": missing_count,
            "missing_percentage": safe_float(missing_percentage),
            "unique_values": unique_count,
            "unique_percentage": safe_float(
                (unique_count / len(non_null)) * 100
                if len(non_null) > 0
                else 0
            ),
            "examples": safe_column_values(series, 5),
            "unit": detect_unit(column),
            "is_numeric": column in numeric_columns,
            "is_date": column in date_columns,
            "is_missing_completely": bool(series.isna().all())
        }

        if column in numeric_data:

            numeric_series = numeric_data[column].dropna()

            profile["numeric_minimum"] = (
                safe_float(numeric_series.min())
                if len(numeric_series) > 0
                else None
            )

            profile["numeric_maximum"] = (
                safe_float(numeric_series.max())
                if len(numeric_series) > 0
                else None
            )

        if column in parsed_dates:

            dates = parsed_dates[column].dropna()

            profile["date_minimum"] = (
                dates.min().isoformat()
                if len(dates) > 0
                else None
            )

            profile["date_maximum"] = (
                dates.max().isoformat()
                if len(dates) > 0
                else None
            )

        profiles[str(column)] = profile

    return profiles


# ============================================================
# MISSING VALUE ANALYSIS
# ============================================================

def calculate_missing_values(df):
    """Calculate missing values for every column."""

    result = {}

    for column in df.columns:

        missing = int(df[column].isna().sum())

        result[str(column)] = {
            "missing_count": missing,
            "missing_percentage": safe_float(
                (missing / len(df)) * 100
                if len(df) > 0
                else 0
            ),
            "present_count": int(len(df) - missing)
        }

    return result


# ============================================================
# CORRELATION ANALYSIS
# ============================================================

def calculate_correlations(df, parameter_columns, numeric_data=None):
    """
    Calculate Pearson correlations between measurement candidates.

    Identifiers and geographic coordinates are excluded by the
    parameter discovery stage.
    """

    correlations = []

    if len(parameter_columns) < 2:
        return correlations

    if numeric_data is None:
        numeric_data = {}

    numeric_df = pd.DataFrame(index=df.index)

    for column in parameter_columns:

        if column in numeric_data:
            numeric_df[column] = numeric_data[column]
        else:
            numeric_df[column] = convert_series_to_numeric(df[column])

    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if numeric_df.shape[1] < 2:
        return correlations

    correlation_matrix = numeric_df.corr(
        method="pearson",
        min_periods=MIN_CORRELATION_RECORDS
    )

    columns = list(correlation_matrix.columns)

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            first = columns[i]
            second = columns[j]

            value = safe_float(
                correlation_matrix.loc[first, second]
            )

            if value is None:
                continue

            absolute_value = abs(value)

            if absolute_value >= 0.70:
                strength = "strong"
            elif absolute_value >= 0.40:
                strength = "moderate"
            else:
                strength = "weak"

            if value > 0:
                direction = "positive"
            elif value < 0:
                direction = "negative"
            else:
                direction = "none"

            paired_count = int(
                numeric_df[[first, second]].dropna().shape[0]
            )

            correlations.append({
                "parameter_1": str(first),
                "parameter_2": str(second),
                "correlation": value,
                "strength": strength,
                "direction": direction,
                "paired_records": paired_count
            })

    correlations.sort(
        key=lambda item: abs(item["correlation"]),
        reverse=True
    )

    return correlations[:MAX_CORRELATIONS]


# ============================================================
# LOCATION ANALYSIS
# ============================================================

def calculate_location_summary(df, metadata, parameter_columns,
                               numeric_data=None):
    """Summarize measurements grouped by detected location columns."""

    summaries = {}

    if numeric_data is None:
        numeric_data = {}

    for location_type, columns in metadata["location_columns"].items():

        for location_column in columns:

            groups = []

            try:
                grouped = df.groupby(
                    location_column,
                    dropna=True
                )

                for location_value, group in grouped:

                    item = {
                        "location": safe_value(location_value),
                        "record_count": int(len(group)),
                        "measurements": {}
                    }

                    for parameter in parameter_columns:

                        if parameter in numeric_data:
                            values = numeric_data[parameter].loc[group.index]
                        else:
                            values = convert_series_to_numeric(
                                group[parameter]
                            )

                        values = values.dropna()

                        if len(values) == 0:
                            continue

                        item["measurements"][parameter] = {
                            "mean": safe_float(values.mean()),
                            "median": safe_float(values.median()),
                            "minimum": safe_float(values.min()),
                            "maximum": safe_float(values.max()),
                            "count": int(len(values))
                        }

                    groups.append(item)

                summaries[str(location_column)] = {
                    "location_type": location_type,
                    "groups": groups[:100]
                }

            except Exception as error:

                summaries[str(location_column)] = {
                    "location_type": location_type,
                    "groups": [],
                    "error": str(error)
                }

    return summaries


# ============================================================
# GEOGRAPHIC SUMMARY
# ============================================================

def calculate_geographic_summary(df, metadata):
    """Summarize detected geographic columns and coordinates."""

    result = {
        "location_fields": {},
        "coordinates": {},
        "available": False
    }

    for location_type, columns in metadata["location_columns"].items():

        for column in columns:

            values = df[column].dropna()

            result["location_fields"][str(column)] = {
                "location_type": location_type,
                "unique_locations": int(values.nunique()),
                "sample_locations": safe_column_values(values, 10)
            }

            result["available"] = True

    for column in (
        metadata["latitude_columns"]
        + metadata["longitude_columns"]
    ):

        values = convert_series_to_numeric(
            df[column]
        ).dropna()

        if len(values) == 0:
            continue

        result["coordinates"][str(column)] = {
            "count": int(len(values)),
            "minimum": safe_float(values.min()),
            "maximum": safe_float(values.max()),
            "mean": safe_float(values.mean()),
            "invalid_count": int(
                len(df) - values.notna().sum()
            )
        }

        result["available"] = True

    return result


# ============================================================
# TIME TREND ANALYSIS
# ============================================================

def calculate_time_trends(df, metadata, parameter_columns,
                          parsed_dates=None, numeric_data=None):
    """
    Calculate annual and monthly measurement trends.

    This is descriptive analysis, not a forecast.
    """

    trends = {}

    if parsed_dates is None:
        parsed_dates = {}

    if numeric_data is None:
        numeric_data = {}

    for date_column in metadata["date_columns"]:

        if date_column in parsed_dates:
            dates = parsed_dates[date_column]
        else:
            dates = parse_datetime_series(df[date_column])

        valid_dates = dates.dropna()

        if len(valid_dates) == 0:
            continue

        date_frame = pd.DataFrame({
            "date": dates
        }, index=df.index)

        date_frame["year"] = date_frame["date"].dt.year
        date_frame["month"] = date_frame["date"].dt.month
        date_frame["year_month"] = (
            date_frame["date"].dt.strftime("%Y-%m")
        )

        date_result = {
            "date_column": str(date_column),
            "minimum_date": valid_dates.min().isoformat(),
            "maximum_date": valid_dates.max().isoformat(),
            "valid_date_count": int(len(valid_dates)),
            "invalid_date_count": int(
                len(df) - len(valid_dates)
            ),
            "yearly_trends": {},
            "monthly_trends": {}
        }

        for parameter in parameter_columns:

            if parameter in numeric_data:
                values = numeric_data[parameter]
            else:
                values = convert_series_to_numeric(df[parameter])

            working = date_frame.copy()

            working["value"] = values

            working = working.dropna(
                subset=["date", "value"]
            )

            if len(working) == 0:
                continue

            yearly = (
                working.groupby("year")["value"]
                .agg(["count", "mean", "min", "max"])
                .reset_index()
            )

            monthly = (
                working.groupby("year_month")["value"]
                .agg(["count", "mean", "min", "max"])
                .reset_index()
            )

            date_result["yearly_trends"][parameter] = [
                {
                    "year": int(row["year"]),
                    "count": int(row["count"]),
                    "mean": safe_float(row["mean"]),
                    "minimum": safe_float(row["min"]),
                    "maximum": safe_float(row["max"])
                }
                for _, row in yearly.iterrows()
            ]

            date_result["monthly_trends"][parameter] = [
                {
                    "period": str(row["year_month"]),
                    "count": int(row["count"]),
                    "mean": safe_float(row["mean"]),
                    "minimum": safe_float(row["min"]),
                    "maximum": safe_float(row["max"])
                }
                for _, row in monthly.iterrows()
            ]

        trends[str(date_column)] = date_result

    return trends


# ============================================================
# DATA QUALITY
# ============================================================

def calculate_data_quality(df, numeric_columns, numeric_data,
                           date_columns, parsed_dates):
    """Calculate overall dataset quality indicators."""

    total_cells = int(df.shape[0] * df.shape[1])

    missing_cells = int(df.isna().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    complete_rows = int(df.dropna().shape[0])

    invalid_numeric_cells = 0

    for column in numeric_columns:

        original_present = int(df[column].notna().sum())

        converted_present = int(
            numeric_data[column].notna().sum()
        )

        invalid_numeric_cells += max(
            0,
            original_present - converted_present
        )

    invalid_date_cells = 0

    for column in date_columns:

        original_present = int(df[column].notna().sum())

        parsed_present = int(
            parsed_dates[column].notna().sum()
        )

        invalid_date_cells += max(
            0,
            original_present - parsed_present
        )

    missing_percentage = (
        (missing_cells / total_cells) * 100
        if total_cells > 0
        else 0
    )

    duplicate_percentage = (
        (duplicate_rows / len(df)) * 100
        if len(df) > 0
        else 0
    )

    if missing_percentage <= 5 and duplicate_percentage <= 1:
        quality_level = "Good"
    elif missing_percentage <= 20 and duplicate_percentage <= 5:
        quality_level = "Moderate"
    else:
        quality_level = "Needs Attention"

    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": safe_float(duplicate_percentage),
        "missing_cells": missing_cells,
        "missing_percentage": safe_float(missing_percentage),
        "invalid_numeric_cells": int(invalid_numeric_cells),
        "invalid_date_cells": int(invalid_date_cells),
        "complete_rows": complete_rows,
        "incomplete_rows": int(len(df) - complete_rows),
        "total_cells": total_cells,
        "quality_level": quality_level
    }


# ============================================================
# DATASET SUMMARY
# ============================================================

def build_dataset_summary(df, column_profiles,
                          numeric_parameters,
                          categorical_statistics,
                          metadata):

    numeric_count = sum(
        1 for profile in column_profiles.values()
        if profile["data_type"] == "numeric"
    )

    categorical_count = sum(
        1 for profile in column_profiles.values()
        if profile["data_type"] in (
            "categorical",
            "categorical_or_text",
            "target_or_label"
        )
    )

    date_count = len(metadata["date_columns"])

    location_count = sum(
        len(columns)
        for columns in metadata["location_columns"].values()
    )

    empty_count = sum(
        1 for profile in column_profiles.values()
        if profile["data_type"] == "empty"
    )

    return {
        "records": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_columns": int(numeric_count),
        "measurement_candidates": int(len(numeric_parameters)),
        "categorical_columns": int(categorical_count),
        "date_columns": int(date_count),
        "location_columns": int(location_count),
        "empty_columns": int(empty_count),
        "categorical_profiles_available": int(
            len(categorical_statistics)
        ),
        "analysis_mode": (
            "dynamic"
            if len(numeric_parameters) > 0
            else "metadata_and_categorical"
        ),
        "column_names": [str(column) for column in df.columns]
    }


# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_dynamic_dataset(df):
    """
    Main AquaSense dynamic dataset analyzer.

    Input:
        pandas DataFrame

    Output:
        JSON-compatible dictionary containing:
        - Dataset summary
        - Every column profile
        - Numeric statistics
        - Categorical statistics
        - Missing values
        - Correlations
        - Location summaries
        - Geographic information
        - Historical trends
        - Data quality

    The function is designed to work with different CSV schemas.
    """

    if df is None:
        raise ValueError("No dataset was provided.")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("The uploaded dataset has no columns.")

    # Work on a copy. Do not modify the original DataFrame.
    df = df.copy()

    # Remove completely blank column names only by assigning
    # a readable fallback name. Data is not removed.
    renamed_columns = []

    for index, column in enumerate(df.columns):

        name = str(column).strip()

        if not name or name.lower().startswith("unnamed:"):
            name = f"unnamed_column_{index + 1}"

        renamed_columns.append(name)

    df.columns = renamed_columns

    # --------------------------------------------------------
    # 1. Detect metadata
    # --------------------------------------------------------

    metadata = find_metadata_columns(df)

    # --------------------------------------------------------
    # 2. Detect numeric columns
    # --------------------------------------------------------

    numeric_discovery = discover_numeric_parameters(
        df,
        metadata
    )

    all_numeric_columns = numeric_discovery["numeric_columns"]

    parameter_columns = numeric_discovery["parameter_columns"]

    numeric_metadata_columns = (
        numeric_discovery["metadata_numeric_columns"]
    )

    numeric_data = numeric_discovery["numeric_data"]

    # --------------------------------------------------------
    # 3. Detect dates
    # --------------------------------------------------------

    date_columns, parsed_dates = discover_date_columns(
        df,
        metadata
    )

    metadata["date_columns"] = date_columns

    # --------------------------------------------------------
    # 4. Units
    # --------------------------------------------------------

    parameter_units = {
        str(column): detect_unit(column)
        for column in parameter_columns
    }

    # --------------------------------------------------------
    # 5. Statistics for measurement candidates
    # --------------------------------------------------------

    parameter_statistics = calculate_parameter_statistics(
        df,
        parameter_columns,
        numeric_data
    )

    # --------------------------------------------------------
    # 6. Statistics for every numeric column
    # --------------------------------------------------------

    all_numeric_statistics = calculate_parameter_statistics(
        df,
        all_numeric_columns,
        numeric_data
    )

    # --------------------------------------------------------
    # 7. Profiles for every column
    # --------------------------------------------------------

    column_profiles = build_column_profiles(
        df,
        all_numeric_columns,
        numeric_data,
        date_columns,
        parsed_dates,
        metadata
    )

    # --------------------------------------------------------
    # 8. Categorical statistics
    # --------------------------------------------------------

    categorical_statistics = calculate_categorical_statistics(
        df,
        column_profiles
    )

    # --------------------------------------------------------
    # 9. Missing-value analysis
    # --------------------------------------------------------

    missing_values = calculate_missing_values(df)

    # --------------------------------------------------------
    # 10. Correlations
    # --------------------------------------------------------

    correlations = calculate_correlations(
        df,
        parameter_columns,
        numeric_data
    )

    # --------------------------------------------------------
    # 11. Location summaries
    # --------------------------------------------------------

    location_summary = calculate_location_summary(
        df,
        metadata,
        parameter_columns,
        numeric_data
    )

    # --------------------------------------------------------
    # 12. Geographic summary
    # --------------------------------------------------------

    geographic_summary = calculate_geographic_summary(
        df,
        metadata
    )

    # --------------------------------------------------------
    # 13. Time trends
    # --------------------------------------------------------

    historical_trends = calculate_time_trends(
        df,
        metadata,
        parameter_columns,
        parsed_dates,
        numeric_data
    )

    # --------------------------------------------------------
    # 14. Data quality
    # --------------------------------------------------------

    data_quality = calculate_data_quality(
        df,
        all_numeric_columns,
        numeric_data,
        date_columns,
        parsed_dates
    )

    # --------------------------------------------------------
    # 15. Non-numeric columns
    # --------------------------------------------------------

    non_numeric_columns = [
        str(column)
        for column in df.columns
        if column not in all_numeric_columns
    ]

    # --------------------------------------------------------
    # 16. Dataset summary
    # --------------------------------------------------------

    dataset_summary = build_dataset_summary(
        df,
        column_profiles,
        parameter_columns,
        categorical_statistics,
        metadata
    )

    # --------------------------------------------------------
    # 17. Build final result
    # --------------------------------------------------------

    result = {
        "engine": "AquaSense Dynamic CSV Intelligence Engine",
        "engine_version": "2.0",

        "total_records": int(len(df)),
        "total_columns": int(len(df.columns)),

        # Backward-compatible keys
        "numeric_parameter_count": int(len(parameter_columns)),
        "numeric_parameters": [
            str(column)
            for column in parameter_columns
        ],
        "non_numeric_columns": non_numeric_columns,

        "parameter_units": parameter_units,
        "parameter_statistics": parameter_statistics,
        "missing_values": missing_values,

        "location_columns": metadata["location_columns"],
        "date_columns": metadata["date_columns"],
        "target_columns": metadata["target_columns"],
        "id_columns": metadata["id_columns"],

        "correlations": correlations,
        "location_summary": location_summary,
        "historical_trends": historical_trends,

        "data_quality": data_quality,

        # New dynamic analysis keys
        "dataset_summary": dataset_summary,

        "column_profiles": column_profiles,

        "column_types": {
            column: profile["data_type"]
            for column, profile in column_profiles.items()
        },

        "all_numeric_columns": [
            str(column)
            for column in all_numeric_columns
        ],

        "numeric_metadata_columns": [
            str(column)
            for column in numeric_metadata_columns
        ],

        "all_numeric_statistics": all_numeric_statistics,

        "categorical_statistics": categorical_statistics,

        "geographic_summary": geographic_summary,

        "latitude_columns": metadata["latitude_columns"],

        "longitude_columns": metadata["longitude_columns"],

        "metadata_columns": [
            str(column)
            for column in metadata["metadata_columns"]
        ],

        "analysis_notes": [
            "All uploaded columns are profiled.",
            "Numeric metadata such as IDs and coordinates are not automatically treated as water-quality measurements.",
            "Categorical columns are analyzed using frequency distributions.",
            "Date columns are analyzed for date ranges and time trends.",
            "Unknown numeric columns receive descriptive statistics only.",
            "Water-quality standards must only be applied to recognized parameters with compatible units.",
            "Correlations describe statistical relationships and do not prove causation.",
            "Historical trends are descriptive and are not forecasts."
        ]
    }

    return result


# ============================================================
# OPTIONAL SIMPLE TEST
# ============================================================

if __name__ == "__main__":

    sample_data = pd.DataFrame({
        "_id": [1, 2, 3, 4, 5],
        "State": [
            "Karnataka",
            "Karnataka",
            "Maharashtra",
            "Kerala",
            "Karnataka"
        ],
        "District": [
            "Shivamogga",
            "Bengaluru",
            "Nagpur",
            "Kochi",
            "Mysuru"
        ],
        "Station": [
            "Station A",
            "Station B",
            "Station C",
            "Station D",
            "Station E"
        ],
        "Latitude": [
            13.9299,
            12.9716,
            21.1458,
            9.9312,
            12.2958
        ],
        "Longitude": [
            75.5681,
            77.5946,
            79.0882,
            76.2673,
            76.6394
        ],
        "Data Acquisition Time": [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
            "2026-01-05"
        ],
        "Suspended Sediments (g/L)": [
            0.12,
            0.15,
            0.18,
            0.11,
            0.14
        ]
    })

    analysis = analyze_dynamic_dataset(sample_data)

    print("\nAquaSense Dynamic CSV Analysis")
    print("=" * 50)

    print("\nDataset Summary:")
    print(analysis["dataset_summary"])

    print("\nColumn Types:")
    print(analysis["column_types"])

    print("\nNumeric Statistics:")
    print(analysis["parameter_statistics"])

    print("\nCategorical Statistics:")
    print(analysis["categorical_statistics"])

    print("\nData Quality:")
    print(analysis["data_quality"])
