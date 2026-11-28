from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

multi_cat_cols = [
    "Marital status", "Application mode", "Course",
    "Previous qualification", "Nacionality",
    "Mother's qualification", "Father's qualification",
    "Mother's occupation", "Father's occupation"
]

binary_cols = [
    "Daytime/evening attendance", "Displaced",
    "Educational special needs", "Debtor",
    "Tuition fees up to date", "Gender",
    "Scholarship holder", "International",
    "no_grade_1st", "no_grade_2nd"
]

def make_preprocessor(features, scale=False, imputer=None):
    """Preprocessing for a given list of features."""
    cat = [c for c in features if c in multi_cat_cols]
    binary = [c for c in features if c in binary_cols]
    num = [c for c in features if c not in cat + binary]

    assert len(cat) + len(binary) + len(num) == len(features)

    steps = []

    if imputer is not None:
        steps.append(("impute", imputer))
    if scale:
            steps.append(("scale", StandardScaler()))

    num_step = Pipeline(steps) if steps else "passthrough"

    return ColumnTransformer([
        ("num", num_step, num),
        ("bin", "passthrough", binary),
        ("cat", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=20,
            sparse_output=False
        ), cat),
    ])

import numpy as np

def add_gdp(data, gdp, nationality_iso, nationality_names):
    """Add the log GDP per capita of the student's country of nationality."""

    iso_to_gdp = dict(zip(gdp["iso3"], gdp["gdp_per_capita_usd"]))

    code_to_gdp = {
        code: iso_to_gdp.get(nationality_iso[name])
        for code, name in nationality_names.items()
    }

    data = data.copy()
    data["gdp_pc_origin"] = np.log(
        data["Nacionality"].map(code_to_gdp).astype(float)
    )

    return data