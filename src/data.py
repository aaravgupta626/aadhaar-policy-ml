"""Load and prepare the State of Aadhaar 2019 in-depth survey files.

This mirrors the preparation in the notebooks (01 and 02): the four
in-depth-survey CSVs are concatenated into an individual-level frame and a
household/member-level frame, sparse columns are dropped, and the modelling
frame is built from the household/member frame with label encoding and random
undersampling of the training set.

The survey CSVs are not bundled in this repo (their original download links
no longer resolve — see data/README.md). Every function here raises a clear
error telling the reader where the files go.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_FILES = [
    "20191118-over-sample-hh.csv",
    "20191118-over-sample-mem.csv",
    "20191118-random-sample-hh.csv",
    "20191118-random-sample-mem.csv",
]

TARGET = "xr_has_aadhaar"

# Label encoding sorts the answer strings alphabetically, so the target
# encodes as 0 = "Don't know", 1 = "No", 2 = "Yes", 3 = "nan" (missing).
# Dropping 0 and 3 leaves a binary target: 1 = does not have Aadhaar
# (the minority class), 2 = has Aadhaar.
DROP_ENCODED_VALUES = (0, 3)


def find_data_dir(start=None):
    """Locate the directory holding the four survey CSVs.

    Looks in <repo root>/data whether called from the repo root or from
    notebooks/ or src/. Raises FileNotFoundError with instructions if the
    files are absent.
    """
    here = Path(start) if start is not None else Path.cwd()
    candidates = [here / "data", here.parent / "data",
                  here.parent.parent / "data"]
    for d in candidates:
        if all((d / name).exists() for name in DATA_FILES):
            return d
    raise FileNotFoundError(
        "Aadhaar survey CSVs not found. Place the four 20191118-*.csv files "
        "in data/ at the repo root — see data/README.md for how to obtain them."
    )


def load_survey(data_dir=None):
    """Return (indepth_individual, indepth_family) DataFrames."""
    data_dir = Path(data_dir) if data_dir is not None else find_data_dir()
    missing = [n for n in DATA_FILES if not (data_dir / n).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing data files in {data_dir}: {', '.join(missing)}. "
            "See data/README.md."
        )
    hh_over = pd.read_csv(data_dir / DATA_FILES[0], low_memory=False)
    mem_over = pd.read_csv(data_dir / DATA_FILES[1], low_memory=False)
    hh_rand = pd.read_csv(data_dir / DATA_FILES[2], low_memory=False)
    mem_rand = pd.read_csv(data_dir / DATA_FILES[3], low_memory=False)
    indepth_individual = pd.concat([hh_over, hh_rand])
    indepth_family = pd.concat([mem_over, mem_rand])
    return indepth_individual, indepth_family


def fill_known_nans(family):
    """Keep three school-related columns from being dropped as sparse.

    Missing answers here are informative ("Don't know"), so they are filled
    before the sparse-column drop instead of letting the columns vanish.
    """
    cols = [
        "xh_school_admission_aadhaar_mandatory",
        "xh_school_admission_denied_due_to_aadhaar",
        "xh_school_mdm_denied_due_to_aadhaar",
    ]
    for col in cols:
        if col in family.columns:
            family[col] = family[col].replace(to_replace=np.nan, value="Don't know")
    return family


def drop_sparse_columns(df, threshold=40.0):
    """Drop columns with more than `threshold` percent missing values.

    The 40% cutoff is pragmatic, not principled: it keeps columns observed
    for most respondents and avoids imputing columns that are mostly missing.
    """
    missing_pct = df.isnull().sum() * 100 / len(df)
    return df.drop(columns=missing_pct[missing_pct > threshold].index)


def prepare_model_frame(family, test_size=0.3, random_state=42):
    """Build the modelling frame from the household/member survey frame.

    Steps (same as the notebooks):
      1. keep object-dtype columns plus the target;
      2. label-encode every column (alphabetical order — see the note on
         DROP_ENCODED_VALUES above for what the target codes mean);
      3. drop the "Don't know" (0) and missing (3) target codes;
      4. drop the redundant urban/rural duplicate column;
      5. 70/30 train/test split;
      6. random-undersample the *training* set only, so the test set stays
         imbalanced and the reported metrics stay honest about the
         minority class.

    Returns (x_train, x_test, y_train, y_test, feature_names).
    """
    # String columns: pandas 3 infers a dedicated `str` dtype for text,
    # so select_dtypes(include="object") would silently drop them. Select
    # by string-ness instead; this works on pandas 2 and 3 alike.
    str_cols = [c for c in family.columns
                if pd.api.types.is_string_dtype(family[c])]
    temp = family[str_cols].copy()
    temp[TARGET] = family[TARGET]
    encoder = LabelEncoder()
    for col in temp.columns:
        temp[col] = encoder.fit_transform(temp[col].astype("str"))
    for code in DROP_ENCODED_VALUES:
        temp = temp.drop(temp[temp[TARGET] == code].index, axis=0)
    temp = temp.drop(columns=["zh_urban_rural2"])

    x = temp.drop(columns=[TARGET, "zh_state_district"])
    y = temp[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=1 - test_size, random_state=random_state
    )
    cols = x_train.columns
    rus = RandomUnderSampler(random_state=0)
    x_train, y_train = rus.fit_resample(x_train, y_train)
    x_train = pd.DataFrame(x_train, columns=cols)
    y_train = pd.Series(y_train)
    return x_train, x_test, y_train, y_test, list(cols)
