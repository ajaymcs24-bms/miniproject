
"""
AquaSense - Dynamic Scientific Health Risk Assessment Engine

Features:
- Supports changing CSV column structures.
- Identifies recognized water-quality parameters.
- Uses standards.py as the source of BIS and WHO references.
- Checks parameter identity and measurement units.
- Compares average values and individual records.
- Separates high attention, review required and undetermined.
- Excludes IDs, coordinates, dates and target columns.
- Does not invent standards for unknown measurements.

This is a screening tool, not a drinking-water safety certification.
"""

import re
import math
import logging

import numpy as np
import pandas as pd

from standards import compare_value


logger = logging.getLogger(__name__)


# =========================================================
# 1. PARAMETER HEALTH CONTEXT
# =========================================================

HEALTH_CONTEXT = {
    "ph": {
        "possible_concerns": [
            "Unusual pH may affect water acceptability.",
            "pH can influence corrosion, scaling and treatment effectiveness."
        ],
        "possible_causes": [
            "Natural mineral composition",
            "Industrial discharge",
            "Chemical contamination",
            "Corrosion or water treatment processes"
        ],
        "recommended_actions": [
            "Repeat pH measurement using a calibrated meter.",
            "Check the water source and treatment process.",
            "Test related chemical parameters."
        ]
    },

    "hardness": {
        "possible_concerns": [
            "High hardness can cause scaling and increase soap consumption.",
            "Its significance depends on water use and mineral composition."
        ],
        "possible_causes": [
            "Dissolved calcium and magnesium minerals",
            "Limestone and other geological formations"
        ],
        "recommended_actions": [
            "Confirm whether hardness is reported as mg/L as CaCO3.",
            "Test calcium and magnesium separately.",
            "Evaluate suitable softening treatment if required."
        ]
    },

    "sulfate": {
        "possible_concerns": [
            "High sulphate concentrations may cause gastrointestinal effects, particularly in people not accustomed to the water."
        ],
        "possible_causes": [
            "Natural mineral deposits",
            "Industrial discharge",
            "Agricultural runoff"
        ],
        "recommended_actions": [
            "Confirm sulphate concentration and units.",
            "Repeat testing through an accredited laboratory.",
            "Investigate possible geological or industrial sources."
        ]
    },

    "turbidity": {
        "possible_concerns": [
            "High turbidity can interfere with effective disinfection.",
            "Suspended particles may indicate inadequate treatment or contamination."
        ],
        "possible_causes": [
            "Soil erosion",
            "Surface runoff",
            "Suspended sediments",
            "Poor filtration",
            "Distribution-system disturbances"
        ],
        "recommended_actions": [
            "Repeat turbidity measurement.",
            "Test E. coli and total coliform separately.",
            "Inspect filtration and disinfection processes."
        ]
    },

    "solids": {
        "possible_concerns": [
            "The health significance cannot be determined until the measurement is identified."
        ],
        "possible_causes": [
            "Dissolved minerals",
            "Suspended particles",
            "Other substances depending on the measurement method"
        ],
        "recommended_actions": [
            "Confirm whether the measurement is TDS, TSS or another solids measurement.",
            "Confirm the unit and analytical method."
        ]
    },

    "tds": {
        "possible_concerns": [
            "High total dissolved solids can affect taste and water acceptability."
        ],
        "possible_causes": [
            "Dissolved minerals",
            "Saline groundwater",
            "Industrial or agricultural contamination"
        ],
        "recommended_actions": [
            "Confirm that the measurement is total dissolved solids.",
            "Verify the concentration unit.",
            "Test individual dissolved ions where appropriate."
        ]
    },

    "chloramines": {
        "possible_concerns": [
            "Chloramine concentration requires verification against applicable drinking-water guidance and exposure conditions."
        ],
        "possible_causes": [
            "Water disinfection treatment",
            "Changes in treatment dosage"
        ],
        "recommended_actions": [
            "Confirm whether the result represents monochloramine or total chloramines.",
            "Verify the concentration unit.",
            "Review the water treatment process."
        ]
    },

    "conductivity": {
        "possible_concerns": [
            "Elevated conductivity can indicate increased dissolved ionic substances.",
            "Conductivity does not identify which contaminants are present."
        ],
        "possible_causes": [
            "Dissolved salts",
            "Mineral-rich groundwater",
            "Industrial or agricultural contamination"
        ],
        "recommended_actions": [
            "Confirm whether conductivity is in µS/cm or mS/cm.",
            "Test individual dissolved ions.",
            "Compare with historical measurements from the same source."
        ]
    },

    "organic_carbon": {
        "possible_concerns": [
            "Organic carbon can indicate the presence of organic matter.",
            "Its health significance depends on the compounds present and treatment conditions."
        ],
        "possible_causes": [
            "Natural organic matter",
            "Wastewater contamination",
            "Agricultural runoff"
        ],
        "recommended_actions": [
            "Confirm whether the measurement is TOC, DOC or another carbon measurement.",
            "Investigate relevant organic contaminants.",
            "Review disinfection by-product monitoring where appropriate."
        ]
    },

    "trihalomethanes": {
        "possible_concerns": [
            "Some trihalomethanes are associated with potential long-term health concerns at sufficient exposure levels."
        ],
        "possible_causes": [
            "Reactions between disinfectants and naturally occurring organic matter",
            "Water treatment and distribution conditions"
        ],
        "recommended_actions": [
            "Identify the individual trihalomethane compounds.",
            "Confirm whether the measurement represents total trihalomethanes.",
            "Verify concentration units and sampling methods."
        ]
    },

    "nitrate": {
        "possible_concerns": [
            "Excessive nitrate exposure can cause methemoglobinemia, particularly in infants."
        ],
        "possible_causes": [
            "Agricultural fertilizers",
            "Sewage contamination",
            "Animal waste",
            "Natural geological sources"
        ],
        "recommended_actions": [
            "Confirm whether the result is nitrate (NO3) or nitrate-nitrogen (NO3-N).",
            "Repeat testing through an accredited laboratory.",
            "Investigate possible agricultural and sewage sources."
        ]
    },

    "fluoride": {
        "possible_concerns": [
            "Long-term excessive fluoride exposure can cause dental or skeletal fluorosis."
        ],
        "possible_causes": [
            "Fluoride-bearing geological formations",
            "Groundwater mineral dissolution",
            "Industrial contamination"
        ],
        "recommended_actions": [
            "Confirm fluoride concentration and units.",
            "Test nearby groundwater sources.",
            "Consult the relevant public-health authority if elevated."
        ]
    },

    "arsenic": {
        "possible_concerns": [
            "Long-term exposure to inorganic arsenic in drinking water is associated with serious health effects, including cancer."
        ],
        "possible_causes": [
            "Natural geological contamination",
            "Mining activities",
            "Industrial discharge"
        ],
        "recommended_actions": [
            "Confirm arsenic concentration through an accredited laboratory.",
            "Request arsenic speciation where appropriate.",
            "Investigate alternative drinking-water sources if contamination is confirmed."
        ]
    },

    "lead": {
        "possible_concerns": [
            "Lead exposure can affect the nervous system, particularly in children."
        ],
        "possible_causes": [
            "Corrosion of plumbing materials",
            "Lead-containing fittings",
            "Industrial contamination"
        ],
        "recommended_actions": [
            "Confirm lead concentration through an accredited laboratory.",
            "Inspect plumbing and fittings.",
            "Follow public-health guidance if lead is detected."
        ]
    },

    "iron": {
        "possible_concerns": [
            "Elevated iron can affect taste, colour and staining.",
            "Its significance depends on concentration and applicable guidance."
        ],
        "possible_causes": [
            "Natural mineral dissolution",
            "Corrosion of pipes",
            "Industrial discharge"
        ],
        "recommended_actions": [
            "Confirm dissolved and total iron where appropriate.",
            "Inspect pipes and storage tanks.",
            "Repeat laboratory testing."
        ]
    },

    "chloride": {
        "possible_concerns": [
            "Elevated chloride can affect taste and may indicate salinity or contamination."
        ],
        "possible_causes": [
            "Natural mineral deposits",
            "Seawater intrusion",
            "Sewage or industrial discharge"
        ],
        "recommended_actions": [
            "Confirm chloride concentration and units.",
            "Test conductivity and other major ions.",
            "Investigate possible saline intrusion."
        ]
    },

    "calcium": {
        "possible_concerns": [
            "Calcium contributes to water hardness and mineral composition."
        ],
        "possible_causes": [
            "Natural geological dissolution",
            "Limestone and mineral deposits"
        ],
        "recommended_actions": [
            "Confirm calcium concentration and units.",
            "Evaluate total hardness and magnesium."
        ]
    },

    "magnesium": {
        "possible_concerns": [
            "Magnesium contributes to total water hardness and mineral composition."
        ],
        "possible_causes": [
            "Natural geological dissolution",
            "Mineral-rich groundwater"
        ],
        "recommended_actions": [
            "Confirm magnesium concentration and units.",
            "Evaluate total hardness and calcium."
        ]
    },

    "manganese": {
        "possible_concerns": [
            "Elevated manganese may affect water acceptability and can be a health concern with prolonged exposure."
        ],
        "possible_causes": [
            "Natural groundwater mineral dissolution",
            "Industrial discharge",
            "Corrosion"
        ],
        "recommended_actions": [
            "Confirm dissolved and total manganese.",
            "Repeat testing through an accredited laboratory.",
            "Investigate the water source."
        ]
    },

    "copper": {
        "possible_concerns": [
            "Elevated copper may cause gastrointestinal effects and may indicate plumbing corrosion."
        ],
        "possible_causes": [
            "Corrosion of copper plumbing",
            "Industrial discharge",
            "Natural mineral sources"
        ],
        "recommended_actions": [
            "Confirm copper concentration.",
            "Inspect plumbing and fittings.",
            "Test first-draw and flushed samples if plumbing contamination is suspected."
        ]
    },

    "cadmium": {
        "possible_concerns": [
            "Long-term cadmium exposure can affect kidney and bone health."
        ],
        "possible_causes": [
            "Industrial discharge",
            "Mining",
            "Contaminated agricultural inputs"
        ],
        "recommended_actions": [
            "Confirm cadmium concentration through an accredited laboratory.",
            "Investigate possible industrial sources.",
            "Follow public-health guidance if contamination is confirmed."
        ]
    },

    "chromium": {
        "possible_concerns": [
            "Health effects depend on chromium concentration and chemical form.",
            "Hexavalent chromium requires particular attention."
        ],
        "possible_causes": [
            "Industrial discharge",
            "Metal processing",
            "Natural geological sources"
        ],
        "recommended_actions": [
            "Confirm total chromium.",
            "Request chromium speciation where appropriate.",
            "Investigate possible industrial contamination."
        ]
    },

    "zinc": {
        "possible_concerns": [
            "Elevated zinc may affect taste and water acceptability."
        ],
        "possible_causes": [
            "Corrosion of galvanized plumbing",
            "Industrial discharge",
            "Natural mineral sources"
        ],
        "recommended_actions": [
            "Confirm zinc concentration and units.",
            "Inspect plumbing and storage systems."
        ]
    },

    "ammonia": {
        "possible_concerns": [
            "Ammonia can indicate contamination or changes in water treatment conditions."
        ],
        "possible_causes": [
            "Wastewater contamination",
            "Agricultural runoff",
            "Natural decomposition of organic matter"
        ],
        "recommended_actions": [
            "Confirm whether the result is expressed as nitrogen.",
            "Investigate possible sewage or agricultural sources."
        ]
    },

    "boron": {
        "possible_concerns": [
            "Elevated boron may be relevant to long-term exposure assessment."
        ],
        "possible_causes": [
            "Natural geological sources",
            "Industrial discharge",
            "Agricultural inputs"
        ],
        "recommended_actions": [
            "Confirm boron concentration and units.",
            "Investigate possible geological or industrial sources."
        ]
    },

    "aluminium": {
        "possible_concerns": [
            "Aluminium can affect water treatment performance and water acceptability."
        ],
        "possible_causes": [
            "Natural mineral dissolution",
            "Coagulant use during water treatment",
            "Industrial discharge"
        ],
        "recommended_actions": [
            "Confirm dissolved and total aluminium.",
            "Review water treatment processes."
        ]
    },

    "nickel": {
        "possible_concerns": [
            "Nickel exposure may be relevant to health assessment, depending on concentration and exposure."
        ],
        "possible_causes": [
            "Industrial discharge",
            "Corrosion of metal fittings",
            "Natural geological sources"
        ],
        "recommended_actions": [
            "Confirm nickel concentration through an accredited laboratory.",
            "Inspect possible industrial or plumbing sources."
        ]
    },

    "selenium": {
        "possible_concerns": [
            "Both insufficient and excessive selenium exposure can be relevant to health."
        ],
        "possible_causes": [
            "Natural geological sources",
            "Mining",
            "Industrial discharge"
        ],
        "recommended_actions": [
            "Confirm selenium concentration and units.",
            "Repeat testing through an accredited laboratory."
        ]
    },

    "mercury": {
        "possible_concerns": [
            "Mercury exposure can affect the nervous system and other organs."
        ],
        "possible_causes": [
            "Industrial discharge",
            "Mining",
            "Natural geological sources"
        ],
        "recommended_actions": [
            "Confirm mercury concentration through an accredited laboratory.",
            "Identify the mercury form where appropriate.",
            "Follow public-health guidance if detected."
        ]
    }
}


# =========================================================
# 2. PARAMETER ALIASES
# =========================================================

PARAMETER_ALIASES = {
    "ph": [
        "ph",
        "phvalue"
    ],

    "hardness": [
        "hardness",
        "totalhardness"
    ],

    "sulfate": [
        "sulfate",
        "sulphate",
        "so4"
    ],

    "turbidity": [
        "turbidity"
    ],

    "solids": [
        "totalsuspendedsolids",
        "tss"
    ],

    "tds": [
        "tds",
        "totaldissolvedsolids"
    ],

    "chloramines": [
        "chloramines",
        "chloramine"
    ],

    "conductivity": [
        "conductivity",
        "electricalconductivity"
    ],

    "organic_carbon": [
        "organiccarbon",
        "totalorganiccarbon",
        "toc",
        "doc"
    ],

    "trihalomethanes": [
        "trihalomethanes",
        "totaltrihalomethanes",
        "thm"
    ],

    "nitrate": [
        "nitrate",
        "no3",
        "nitrateno3",
        "nitratenitrogen",
        "no3n"
    ],

    "fluoride": ["fluoride"],
    "arsenic": ["arsenic"],
    "lead": ["lead"],
    "iron": ["iron"],

    "chloride": [
        "chloride",
        "chlorides"
    ],

    "calcium": ["calcium"],
    "magnesium": ["magnesium"],
    "manganese": ["manganese"],
    "copper": ["copper"],
    "cadmium": ["cadmium"],
    "chromium": ["chromium"],
    "zinc": ["zinc"],

    "ammonia": [
        "ammonia",
        "ammonium"
    ],

    "boron": ["boron"],

    "aluminium": [
        "aluminium",
        "aluminum"
    ],

    "nickel": ["nickel"],
    "selenium": ["selenium"],
    "mercury": ["mercury"]
}


# =========================================================
# 3. METADATA DETECTION
# =========================================================

TARGET_ALIASES = {
    "potability",
    "potable",
    "target",
    "label",
    "class",
    "waterqualityclass"
}

ID_ALIASES = {
    "id",
    "sampleid",
    "recordid",
    "stationid",
    "wellid",
    "serialnumber",
    "sno",
    "index"
}

METADATA_ALIASES = {
    "state",
    "statename",
    "province",
    "district",
    "districtname",
    "block",
    "taluk",
    "taluka",
    "tehsil",
    "subdistrict",
    "village",
    "grampanchayat",
    "panchayat",
    "watersource",
    "sourcetype",
    "latitude",
    "longitude",
    "lat",
    "lon",
    "long",
    "pincode",
    "postalcode",
    "year",
    "month",
    "day",
    "station",
    "agency",
    "river",
    "basin",
    "tributary",
    "subtributary",
    "localsriver"
}


def normalize_name(value):
    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).strip().lower()
    )


def identify_parameter(column_name):
    """
    Strict parameter identification.

    Exact aliases are preferred. This avoids treating unrelated
    names such as 'Lead Time' as a lead concentration.
    """

    name = str(column_name).strip()

    name = re.sub(
        r"[\(\[].*?[\)\]]",
        "",
        name
    )

    normalized = normalize_name(name)

    for parameter, aliases in PARAMETER_ALIASES.items():

        for alias in aliases:

            if normalized == normalize_name(alias):
                return parameter

    return None


def get_numeric_values(series):

    values = pd.to_numeric(
        series,
        errors="coerce"
    )

    values = values.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return values.dropna()


def get_unit_from_column(column_name):

    match = re.search(
        r"[\(\[]\s*([^\)\]]+)\s*[\)\]]",
        str(column_name)
    )

    if match:
        return match.group(1).strip()

    return None


def safe_number(value):

    try:

        number = float(value)

        if not math.isfinite(number):
            return None

        return round(number, 4)

    except (ValueError, TypeError):
        return None


def is_metadata_column(column_name):
    """
    Exclude known metadata and target columns.

    Matching is based on normalized exact names rather than
    broad substring matching.
    """

    name = normalize_name(column_name)

    if name in TARGET_ALIASES:
        return True

    if name in ID_ALIASES:
        return True

    if name in METADATA_ALIASES:
        return True

    if name.endswith("date"):
        return True

    if name.endswith("datetime"):
        return True

    if name.endswith("timestamp"):
        return True

    if name.endswith("id"):
        return True

    return False


# =========================================================
# 4. STATISTICAL ANALYSIS
# =========================================================

def calculate_statistics(series):

    converted = pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    values = converted.dropna()

    if values.empty:
        return None

    q1 = values.quantile(0.25)

    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_limit = q1 - 1.5 * iqr

    upper_limit = q3 + 1.5 * iqr

    outliers = values[
        (values < lower_limit)
        | (values > upper_limit)
    ]

    return {
        "count": int(values.count()),

        "missing": int(converted.isna().sum()),

        "mean": safe_number(values.mean()),

        "median": safe_number(values.median()),

        "minimum": safe_number(values.min()),

        "maximum": safe_number(values.max()),

        "standard_deviation": safe_number(values.std()),

        "q1": safe_number(q1),

        "q3": safe_number(q3),

        "iqr": safe_number(iqr),

        "outlier_count": int(len(outliers)),

        "outlier_percentage": safe_number(
            len(outliers) / len(values) * 100
        )
    }


# =========================================================
# 5. STANDARDS REGISTRY INTEGRATION
# =========================================================

def compare_with_standard(
    column_name,
    parameter_key,
    value
):
    """
    Uses standards.py as the only source of configured references.

    Expected interface:
        compare_value(parameter, value, unit)
    """

    actual_unit = get_unit_from_column(
        column_name
    )

    if parameter_key == "ph" and actual_unit is None:
        actual_unit = "dimensionless"

    try:

        comparison = compare_value(
            parameter_key,
            value,
            actual_unit
        )

    except Exception:

        logger.exception(
            "Standard comparison failed for %s",
            column_name
        )

        return {
            "status": "comparison_error",
            "message": (
                "The standards comparison could not be completed."
            ),
            "standard": None,
            "bis": None,
            "who": None
        }

    if not isinstance(comparison, dict):

        return {
            "status": "comparison_error",
            "message": (
                "Unexpected response from standards.py."
            ),
            "standard": None,
            "bis": None,
            "who": None
        }

    return {
        "status": comparison.get(
            "status",
            "unknown_parameter"
        ),

        "message": comparison.get("message"),

        "standard": comparison,

        "bis": comparison.get("bis"),

        "who": comparison.get("who"),

        "health_based_reference": comparison.get(
            "health_based_reference"
        )
    }


# =========================================================
# 6. COMPARISON CLASSIFICATION
# =========================================================

def classify_comparison(comparison_result):

    if not comparison_result:
        return "undetermined"

    comparison = (
        comparison_result.get("standard") or {}
    )

    bis = comparison.get("bis") or {}

    who = comparison.get("who") or {}

    bis_status = bis.get("status")

    who_status = who.get("status")

    if (
        bis_status == "above_permissible_or_no_relaxation"
        or who_status == "above_guideline"
    ):
        return "high"

    if bis_status == "above_acceptable_within_permissible":
        return "review_required"

    if bis_status == "outside_acceptable":
        return "review_required"

    if bis_status == "within_acceptable":
        return "within_configured_limit"

    if who_status == "within_guideline":
        return "within_configured_limit"

    return "undetermined"


# =========================================================
# 7. INDIVIDUAL SAMPLE COMPARISON
# =========================================================

def analyse_individual_samples(
    series,
    column_name,
    parameter_key
):

    values = pd.to_numeric(
        series,
        errors="coerce"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    )

    valid_values = values.dropna()

    total = int(len(valid_values))

    result = {
        "records_checked": total,

        "records_compared": 0,

        "records_above_reference": 0,

        "records_with_review_required": 0,

        "records_within_configured_limit": 0,

        "records_undetermined": 0,

        "above_reference_percentage": None,

        "review_required_percentage": None,

        "comparison_available": False,

        "sample_comparison_note": None
    }

    if total == 0:

        result["sample_comparison_note"] = (
            "No valid numeric measurements were available."
        )

        return result

    if not parameter_key:

        result["records_undetermined"] = total

        result["sample_comparison_note"] = (
            "Parameter identity is unverified. Individual "
            "standard comparisons were not attempted."
        )

        return result

    counts = {
        "high": 0,
        "review_required": 0,
        "within_configured_limit": 0,
        "undetermined": 0
    }

    frequencies = valid_values.value_counts(
        dropna=True
    )

    for value, frequency in frequencies.items():

        comparison = compare_with_standard(
            column_name,
            parameter_key,
            float(value)
        )

        classification = classify_comparison(
            comparison
        )

        counts[classification] += int(frequency)

    result["records_above_reference"] = counts["high"]

    result["records_with_review_required"] = (
        counts["review_required"]
    )

    result["records_within_configured_limit"] = (
        counts["within_configured_limit"]
    )

    result["records_undetermined"] = (
        counts["undetermined"]
    )

    result["records_compared"] = (
        counts["high"]
        + counts["review_required"]
        + counts["within_configured_limit"]
    )

    result["comparison_available"] = (
        result["records_compared"] > 0
    )

    if result["comparison_available"]:

        result["above_reference_percentage"] = safe_number(
            counts["high"] / total * 100
        )

        result["review_required_percentage"] = safe_number(
            counts["review_required"] / total * 100
        )

    else:

        result["sample_comparison_note"] = (
            "Individual comparison could not be completed "
            "because parameter identity, unit or reference "
            "was not verified."
        )

    return result


# =========================================================
# 8. PARAMETER HEALTH ASSESSMENT
# =========================================================

def assess_parameter(frame, column_name):

    series = frame[column_name]

    statistics = calculate_statistics(
        series
    )

    if statistics is None:
        return None

    parameter_key = identify_parameter(
        column_name
    )

    context = HEALTH_CONTEXT.get(
        parameter_key,
        {}
    )

    mean_value = statistics["mean"]

    if parameter_key:

        standard_result = compare_with_standard(
            column_name,
            parameter_key,
            mean_value
        )

    else:

        standard_result = {
            "status": "unknown_parameter",

            "message": (
                "The parameter was detected statistically, "
                "but its identity could not be confidently verified."
            ),

            "standard": None,
            "bis": None,
            "who": None
        }

    average_risk = classify_comparison(
        standard_result
    )

    sample_results = analyse_individual_samples(
        series,
        column_name,
        parameter_key
    )

    if sample_results["records_above_reference"] > 0:

        risk_level = "high"

    elif sample_results["records_with_review_required"] > 0:

        risk_level = "review_required"

    else:

        risk_level = average_risk

    unit = get_unit_from_column(
        column_name
    )

    if not unit and parameter_key == "ph":
        unit = "dimensionless"

    if not unit:
        unit = "Not provided"

    if not parameter_key:

        confidence = "Unverified parameter identity"

    elif standard_result["status"] in (
        "unit_mismatch",
        "unit_unverified",
        "reference_not_verified",
        "comparison_error",
        "invalid_value"
    ):

        confidence = "Limited"

    else:

        confidence = "Preliminary"

    return {
        "column": str(column_name),

        "parameter": parameter_key or str(column_name),

        "unit": unit,

        "statistics": statistics,

        "standard_comparison": standard_result,

        "individual_sample_assessment": sample_results,

        "risk_level": risk_level,

        "possible_health_concerns": context.get(
            "possible_concerns",
            [
                "Health significance cannot be determined "
                "until the measurement is identified."
            ]
        ),

        "possible_causes": context.get(
            "possible_causes",
            [
                "The measurement requires further investigation."
            ]
        ),

        "recommended_actions": context.get(
            "recommended_actions",
            [
                "Confirm the parameter name, measurement method and unit.",
                "Consult an accredited water-testing laboratory."
            ]
        ),

        "confidence": confidence
    }


# =========================================================
# 9. DATASET SUMMARY
# =========================================================

def calculate_overall_summary(parameter_results):

    summary = {
        "total_numeric_parameters": len(parameter_results),

        "within_configured_limits": 0,

        "review_required": 0,

        "high_attention": 0,

        "undetermined": 0,

        "parameters_with_individual_exceedances": 0,

        "total_individual_exceedances": 0,

        "total_individual_reviews": 0,

        "total_individual_within_limits": 0,

        "total_individual_undetermined": 0
    }

    for parameter in parameter_results:

        risk = parameter.get(
            "risk_level",
            "undetermined"
        )

        if risk == "within_configured_limit":

            summary["within_configured_limits"] += 1

        elif risk == "review_required":

            summary["review_required"] += 1

        elif risk == "high":

            summary["high_attention"] += 1

        else:

            summary["undetermined"] += 1

        individual = parameter.get(
            "individual_sample_assessment",
            {}
        )

        exceedances = int(
            individual.get(
                "records_above_reference",
                0
            ) or 0
        )

        reviews = int(
            individual.get(
                "records_with_review_required",
                0
            ) or 0
        )

        within = int(
            individual.get(
                "records_within_configured_limit",
                0
            ) or 0
        )

        undetermined = int(
            individual.get(
                "records_undetermined",
                0
            ) or 0
        )

        summary["total_individual_exceedances"] += exceedances

        summary["total_individual_reviews"] += reviews

        summary["total_individual_within_limits"] += within

        summary["total_individual_undetermined"] += undetermined

        if exceedances > 0:

            summary[
                "parameters_with_individual_exceedances"
            ] += 1

    return summary


# =========================================================
# 10. COMPLETE DATASET HEALTH ASSESSMENT
# =========================================================

def build_health_assessment(frame):
    """
    Main public function called by app.py:

        health_assessment = build_health_assessment(frame)

    Recognized water-quality parameters receive standards-based
    screening. Other numeric columns are statistically profiled
    but do not receive invented drinking-water limits.
    """

    if frame is None or frame.empty:

        return {
            "status": "error",

            "message": "The uploaded dataset is empty.",

            "overall_status": "no_data",

            "dataset_information": {},

            "summary": {},

            "parameters": [],

            "skipped_columns": [],

            "disclaimer": (
                "No assessment was possible because the dataset is empty."
            )
        }

    parameter_results = []

    skipped_columns = []

    for column in frame.columns:

        if is_metadata_column(column):

            skipped_columns.append(str(column))

            continue

        numeric_values = get_numeric_values(
            frame[column]
        )

        if numeric_values.empty:

            skipped_columns.append(str(column))

            continue

        try:

            result = assess_parameter(
                frame,
                column
            )

            if result:
                parameter_results.append(result)

        except Exception:

            logger.exception(
                "Failed to assess parameter: %s",
                column
            )

            skipped_columns.append(str(column))

    summary = calculate_overall_summary(
        parameter_results
    )

    if summary["high_attention"] > 0:

        overall_status = "potential_concern_detected"

    elif summary["review_required"] > 0:

        overall_status = "review_required"

    elif summary["undetermined"] > 0:

        overall_status = "insufficient_reference_data"

    elif parameter_results:

        overall_status = (
            "no_configured_limit_exceedance_detected"
        )

    else:

        overall_status = "no_numeric_parameters_found"

    return {
        "status": "success",

        "overall_status": overall_status,

        "dataset_information": {
            "total_records": int(len(frame)),

            "total_columns": int(len(frame.columns)),

            "numeric_parameters_analysed": len(
                parameter_results
            ),

            "skipped_columns": len(
                skipped_columns
            )
        },

        "summary": summary,

        "parameters": parameter_results,

        "skipped_columns": skipped_columns,

        "disclaimer": (
            "This is a preliminary data-based screening assessment, "
            "not a medical diagnosis or drinking-water safety "
            "certification. Dataset averages can hide individual "
            "measurements that require attention. BIS and WHO "
            "comparisons depend on verified parameter identity, "
            "measurement units, sample type and applicable reference "
            "requirements. Confirm concerning results through "
            "accredited laboratory testing."
        )
    }


# =========================================================
# 11. TERMINAL TEST
# =========================================================

if __name__ == "__main__":

    print("AquaSense Health Risk Engine")

    print("Standards registry: Connected")

    print(
        "Health context parameters:",
        len(HEALTH_CONTEXT)
    )

    print(
        "Parameter aliases:",
        len(PARAMETER_ALIASES)
    )

    print(
        "Health assessment function: Ready"
    )
