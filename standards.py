
"""
AquaSense BIS/WHO Drinking-Water Reference Registry

Configured references:
- BIS IS 10500:2012 (Second Revision)
- WHO Guidelines for Drinking-water Quality,
  fourth edition with addenda.

Comparisons require compatible units.
These are screening references, not a water-safety certification.
"""

import math
import re


BIS_SOURCE = "BIS IS 10500:2012 (Second Revision)"

WHO_SOURCE = (
    "WHO Guidelines for Drinking-water Quality, "
    "fourth edition with addenda"
)


# =========================================================
# 1. BIS REFERENCE REGISTRY
# =========================================================

BIS = {
    "ph": {
        "unit": "dimensionless",
        "min": 6.5,
        "max": 8.5,
        "permissible": None
    },
    "turbidity": {
        "unit": "NTU",
        "max": 1.0,
        "permissible": 5.0
    },
    "tds": {
        "unit": "mg/L",
        "max": 500.0,
        "permissible": 2000.0
    },
    "hardness": {
        "unit": "mg/L as CaCO3",
        "max": 200.0,
        "permissible": 600.0
    },
    "aluminium": {
        "unit": "mg/L",
        "max": 0.03,
        "permissible": 0.2
    },
    "ammonia": {
        "unit": "mg/L as N",
        "max": 0.5,
        "permissible": None
    },
    "boron": {
        "unit": "mg/L",
        "max": 0.5,
        "permissible": 1.0
    },
    "calcium": {
        "unit": "mg/L",
        "max": 75.0,
        "permissible": 200.0
    },
    "chloramines": {
        "unit": "mg/L as Cl2",
        "max": 4.0,
        "permissible": None
    },
    "chloride": {
        "unit": "mg/L",
        "max": 250.0,
        "permissible": 1000.0
    },
    "copper": {
        "unit": "mg/L",
        "max": 0.05,
        "permissible": 1.5
    },
    "fluoride": {
        "unit": "mg/L",
        "max": 1.0,
        "permissible": 1.5
    },
    "iron": {
        "unit": "mg/L",
        "max": 0.3,
        "permissible": None
    },
    "magnesium": {
        "unit": "mg/L",
        "max": 30.0,
        "permissible": 100.0
    },
    "manganese": {
        "unit": "mg/L",
        "max": 0.1,
        "permissible": 0.3
    },
    "nitrate": {
        "unit": "mg/L as NO3",
        "max": 45.0,
        "permissible": None
    },
    "selenium": {
        "unit": "mg/L",
        "max": 0.01,
        "permissible": None
    },
    "sulfate": {
        "unit": "mg/L",
        "max": 200.0,
        "permissible": 400.0
    },
    "zinc": {
        "unit": "mg/L",
        "max": 5.0,
        "permissible": 15.0
    },
    "cadmium": {
        "unit": "mg/L",
        "max": 0.003,
        "permissible": None
    },
    "lead": {
        "unit": "mg/L",
        "max": 0.01,
        "permissible": None
    },
    "mercury": {
        "unit": "mg/L",
        "max": 0.001,
        "permissible": None
    },
    "nickel": {
        "unit": "mg/L",
        "max": 0.02,
        "permissible": None
    },
    "chromium": {
        "unit": "mg/L",
        "max": 0.05,
        "permissible": None
    },
    "arsenic": {
        "unit": "mg/L",
        "max": 0.01,
        "permissible": 0.05
    }
}


# =========================================================
# 2. WHO GUIDELINE REGISTRY
# =========================================================

# Format: parameter: (guideline value, provisional)

WHO = {
    "arsenic": (0.01, True),
    "boron": (2.4, False),
    "cadmium": (0.003, False),
    "chromium": (0.05, False),
    "fluoride": (1.5, False),
    "manganese": (0.08, True),
    "selenium": (0.04, True),
    "copper": (2.0, False),
    "nickel": (0.07, False),
    "lead": (0.01, True),
    "mercury": (0.006, True),
    "chloramines": (3.0, False),
    "nitrate": (50.0, False)
}


# =========================================================
# 3. PARAMETER NORMALISATION
# =========================================================

PARAMETER_ALIASES = {
    "ph": "ph",
    "p_h": "ph",
    "turbidity": "turbidity",
    "tds": "tds",
    "total_dissolved_solids": "tds",
    "hardness": "hardness",
    "total_hardness": "hardness",
    "aluminium": "aluminium",
    "aluminum": "aluminium",
    "ammonia": "ammonia",
    "ammonium": "ammonia",
    "boron": "boron",
    "calcium": "calcium",
    "chloramines": "chloramines",
    "chloramine": "chloramines",
    "chloride": "chloride",
    "copper": "copper",
    "fluoride": "fluoride",
    "iron": "iron",
    "magnesium": "magnesium",
    "manganese": "manganese",
    "nitrate": "nitrate",
    "no3": "nitrate",
    "nitrate_no3": "nitrate",
    "selenium": "selenium",
    "sulfate": "sulfate",
    "sulphate": "sulfate",
    "so4": "sulfate",
    "zinc": "zinc",
    "cadmium": "cadmium",
    "lead": "lead",
    "mercury": "mercury",
    "nickel": "nickel",
    "chromium": "chromium",
    "arsenic": "arsenic"
}


def normalize_parameter(parameter):
    key = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(parameter).strip().lower()
    ).strip("_")

    return PARAMETER_ALIASES.get(key, key)


# =========================================================
# 4. UNIT NORMALISATION
# =========================================================

def _unit_key(unit):

    if unit is None:
        return None

    s = str(unit).strip().lower()

    s = s.replace("µ", "u")
    s = s.replace("μ", "u")

    s = s.replace("litres", "l")
    s = s.replace("litre", "l")
    s = s.replace("liters", "l")
    s = s.replace("liter", "l")

    s = s.replace("milligrams", "mg")
    s = s.replace("milligram", "mg")
    s = s.replace("micrograms", "ug")
    s = s.replace("microgram", "ug")
    s = s.replace("mcg", "ug")

    s = re.sub(r"\s+", "", s)

    s = s.replace("per", "/")
    s = s.replace("l-1", "/l")

    aliases = {
        "1": "dimensionless",
        "unitless": "dimensionless",
        "dimensionless": "dimensionless",
        "ph": "dimensionless",

        "mgl": "mg/l",
        "mg/l": "mg/l",

        "ugl": "ug/l",
        "ug/l": "ug/l",

        "ntu": "ntu",

        "mg/lascaco3": "mg/lascaco3",
        "mg/lascl2": "mg/lasc l2",
        "mg/lasno3": "mg/lasno3",
        "mg/lasn": "mg/lasn"
    }

    return aliases.get(s, s or None)


# =========================================================
# 5. SAFE UNIT CONVERSION
# =========================================================

def _convert(value, supplied, expected):

    actual_unit = _unit_key(supplied)
    expected_unit = _unit_key(expected)

    if actual_unit is None or expected_unit is None:
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    # Exact unit match.
    if actual_unit == expected_unit:
        return number

    # Only convert generic mass-concentration units.
    # Compound units such as "mg/L as N" must never be
    # converted as if they were generic mg/L.

    if actual_unit == "ug/l" and expected_unit == "mg/l":
        return number / 1000.0

    if actual_unit == "mg/l" and expected_unit == "ug/l":
        return number * 1000.0

    return None


# =========================================================
# 6. BIS COMPARISON
# =========================================================

def _bis_compare(key, value, unit):

    ref = BIS.get(key)

    if ref is None:
        return {
            "status": "reference_not_verified",
            "message": "No BIS reference configured.",
            "source": BIS_SOURCE
        }

    actual = _convert(
        value,
        unit,
        ref["unit"]
    )

    if actual is None:

        status = (
            "unit_unverified"
            if unit is None
            else "unit_mismatch"
        )

        return {
            "status": status,
            "message": f"Expected unit: {ref['unit']}",
            "expected_unit": ref["unit"],
            "actual_unit": unit,
            "source": BIS_SOURCE
        }

    # pH range comparison.
    if key == "ph":

        inside = (
            ref["min"] <= actual <= ref["max"]
        )

        return {
            "status": (
                "within_acceptable"
                if inside
                else "outside_acceptable"
            ),

            "value": actual,
            "unit": ref["unit"],

            "acceptable_min": ref["min"],
            "acceptable_max": ref["max"],

            "permissible_min": None,
            "permissible_max": None,

            "no_relaxation": True,

            "source": BIS_SOURCE,

            "message": (
                "Within BIS pH range."
                if inside
                else "Outside BIS pH range; no relaxation is specified."
            )
        }

    acceptable = ref["max"]
    permissible = ref["permissible"]

    if actual <= acceptable:

        status = "within_acceptable"
        message = "At or below BIS acceptable limit."

    elif permissible is not None and actual <= permissible:

        status = "above_acceptable_within_permissible"

        message = (
            "Above acceptable limit but within permissible limit "
            "(absence of alternate source only)."
        )

    else:

        status = "above_permissible_or_no_relaxation"

        message = (
            "Above permissible limit, or above acceptable limit "
            "where no relaxation is specified."
        )

    return {
        "status": status,
        "value": actual,
        "unit": ref["unit"],

        "acceptable_max": acceptable,
        "permissible_max": permissible,

        "no_relaxation": permissible is None,

        "source": BIS_SOURCE,
        "message": message
    }


# =========================================================
# 7. WHO COMPARISON
# =========================================================

def _who_compare(key, value, unit):

    ref = WHO.get(key)

    if ref is None:
        return {
            "status": "no_numeric_guideline_in_registry",
            "message": (
                "No single WHO numerical guideline configured "
                "for this parameter."
            ),
            "source": WHO_SOURCE
        }

    guideline, provisional = ref

    expected = (
        "mg/L as NO3"
        if key == "nitrate"
        else "mg/L"
    )

    actual = _convert(
        value,
        unit,
        expected
    )

    if actual is None:

        status = (
            "unit_unverified"
            if unit is None
            else "unit_mismatch"
        )

        return {
            "status": status,
            "message": f"WHO comparison requires {expected}.",
            "expected_unit": expected,
            "actual_unit": unit,
            "source": WHO_SOURCE
        }

    status = (
        "within_guideline"
        if actual <= guideline
        else "above_guideline"
    )

    return {
        "status": status,

        "value": actual,
        "unit": expected,

        "guideline_value": guideline,
        "provisional": provisional,

        "source": WHO_SOURCE,

        "message": (
            "At or below WHO guideline."
            if status == "within_guideline"
            else "Above WHO guideline."
        )
    }


# =========================================================
# 8. MAIN COMPARISON FUNCTION
# =========================================================

def compare_value(parameter, value, unit=None):
    """
    Compare one measurement with configured BIS and WHO references.

    Example:
        compare_value("fluoride", 1.8, "mg/L")
    """

    key = normalize_parameter(parameter)

    try:
        number = float(value)

    except (TypeError, ValueError):

        return {
            "status": "invalid_value",
            "message": "Value is not numeric.",
            "parameter": key,
            "bis": None,
            "who": None,
            "health_based_reference": False
        }

    if not math.isfinite(number):

        return {
            "status": "invalid_value",
            "message": "Value must be finite.",
            "parameter": key,
            "bis": None,
            "who": None,
            "health_based_reference": False
        }

    bis = _bis_compare(
        key,
        number,
        unit
    )

    who = _who_compare(
        key,
        number,
        unit
    )

    statuses = {
        bis.get("status"),
        who.get("status")
    }

    if "unit_mismatch" in statuses:
        overall = "unit_mismatch"

    elif "unit_unverified" in statuses:
        overall = "unit_unverified"

    elif bis.get("status") == "reference_not_verified":
        overall = "reference_not_verified"

    elif key not in BIS and key not in WHO:
        overall = "unknown_parameter"

    else:
        overall = "comparison_available"

    return {
        "status": overall,

        "parameter": key,
        "value": number,
        "unit": unit,

        "bis": bis,
        "who": who,

        "health_based_reference": key in WHO,

        "message": (
            "BIS and WHO comparisons are reported separately."
        ),

        "sources": {
            "bis": BIS_SOURCE,
            "who": WHO_SOURCE
        }
    }


# =========================================================
# 9. COMPARE DATASET STATISTICS
# =========================================================

def compare_dataset_statistics(statistics, unit=None):
    """
    Compare a dictionary of dataset parameter statistics.

    Accepted examples:

    {
        "fluoride": {
            "mean": 1.8,
            "unit": "mg/L"
        },
        "arsenic": {
            "mean": 0.02,
            "unit": "mg/L"
        }
    }

    Also accepts simple numeric values.
    """

    if not isinstance(statistics, dict):
        raise TypeError(
            "statistics must be a dictionary."
        )

    results = {}

    for parameter, details in statistics.items():

        if isinstance(details, dict):

            value = (
                details.get("mean")
                if details.get("mean") is not None
                else details.get("value")
            )

            actual_unit = (
                details.get("unit")
                if details.get("unit") is not None
                else unit
            )

        else:

            value = details
            actual_unit = unit

        if value is None:

            results[parameter] = {
                "status": "missing_value",
                "message": "No mean or value was provided."
            }

            continue

        results[parameter] = compare_value(
            parameter,
            value,
            actual_unit
        )

    return results


# =========================================================
# 10. REGISTRY METADATA
# =========================================================

def get_registry_metadata():

    return {
        "registry_name": "AquaSense BIS/WHO Reference Registry",

        "bis_source": BIS_SOURCE,

        "who_source": WHO_SOURCE,

        "bis_parameter_count": len(BIS),

        "who_parameter_count": len(WHO),

        "configured_parameters": sorted(
            set(BIS.keys()) | set(WHO.keys())
        ),

        "bis_only_parameters": sorted(
            set(BIS.keys()) - set(WHO.keys())
        ),

        "who_only_parameters": sorted(
            set(WHO.keys()) - set(BIS.keys())
        ),

        "unit_conversion_policy": (
            "Only generic mg/L and ug/L conversions are allowed. "
            "Compound units such as mg/L as N, mg/L as NO3, "
            "mg/L as CaCO3 and mg/L as Cl2 require exact matching."
        ),

        "disclaimer": (
            "Configured references are screening references. "
            "Verify the applicable standard, edition, parameter "
            "definition, sample type and unit before interpreting "
            "results as regulatory compliance."
        )
    }


# =========================================================
# 11. TERMINAL TEST
# =========================================================

if __name__ == "__main__":

    print("AquaSense Standards Registry")

    print("BIS parameters:", len(BIS))
    print("WHO parameters:", len(WHO))

    print("\nFluoride test:")

    print(
        compare_value(
            "fluoride",
            1.8,
            "mg/L"
        )
    )

    print("\nRegistry metadata:")

    print(get_registry_metadata())
