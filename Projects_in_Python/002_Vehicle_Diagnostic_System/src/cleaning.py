"""
cleaning.py
-----------
This file cleans the raw vehicle dataset step by step.
It uses the same decisions that were tested and proved earlier:
  1. remove repeated rows
  2. tidy the text (spaces, capital/small letters)
  3. mark '-' as missing, make 'unknown' look the same everywhere
  4. change number-like text and date-like text to real numbers and dates
  5. set impossible values to missing
  6. fill the missing values
We use only pandas (to hold the table) and numpy (for numbers).
The KNN fill is written by hand. The tests/ folder checks it
against the scikit-learn library (the library is used ONLY to check).

How to run:   python src/cleaning.py
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Settings (all numbers in one place so they are easy to find)
# ---------------------------------------------------------------------

# The lowest and highest value that is possible in real life for each number column.
# A value outside this range is a mistake in the data.
VALID_RANGE = {
    'Year':                        (1995, 2026),
    'Mileage_KM':                  (1, 400000),
    'Engine_Displacement_CC':      (600, 6000),
    'Fuel_Efficiency_kmpl':        (1, 60),
    'Estimated_Repair_Time_Hours': (0.1, 40),
    'Customer_Rating':             (1, 5),
}

# These 4 columns are used to find "similar" vehicles for the KNN fill
KNN_COLUMNS = ['Year', 'Mileage_KM', 'Engine_Displacement_CC', 'Fuel_Efficiency_kmpl']

# The date column comes in 4 different styles. We try them one by one.
DATE_FORMATS = ['%d-%m-%y',    # example: 04-05-26
                '%d.%m.%Y',    # example: 29.12.2025
                '%m/%d/%Y',    # example: 07/29/2025
                '%d-%b-%y']    # example: 08-Oct-24


# ---------------------------------------------------------------------
# Step 1: remove repeated rows
# ---------------------------------------------------------------------
def remove_repeated_rows(df):
    # drop_duplicates keeps the first copy and removes the repeated copies
    df = df.drop_duplicates()
    # Numbering of rows starts again from 0 (so there are no gaps)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Step 2: tidy the text
# Example: ' SUV ', 'suv' and 'SUV' are all the same thing.
# ---------------------------------------------------------------------
def tidy_text(df, text_cols):
    for col in text_cols:
        # Remove extra spaces at the start and end, and make double spaces single
        clean = df[col].str.strip().str.replace(r'\s+', ' ', regex=True)
        # A small-letter copy is used only to find which values are "the same"
        lower = clean.str.lower()
        # For every small-letter value, find the spelling that is used most often
        best_spelling = {}
        for value in lower.dropna().unique():
            best_spelling[value] = clean[lower == value].value_counts().index[0]
        # Write the most common spelling everywhere
        df[col] = lower.map(best_spelling)
    return df


# ---------------------------------------------------------------------
# Step 3: '-' means missing, and 'unknown' must look the same everywhere
# ---------------------------------------------------------------------
def fix_dash_and_unknown(df, text_cols):
    # A '-' in a cell means "no value", so it becomes NaN (NaN = missing)
    df = df.replace('-', np.nan)
    for col in text_cols:
        is_unknown = df[col].str.lower().isin(['unknown', 'not available'])
        df.loc[is_unknown, col] = 'Unknown'
    return df


# ---------------------------------------------------------------------
# Step 4: change number-like text and date-like text to real types
# ---------------------------------------------------------------------
def parse_one_date(text):
    # Try every date style. The first style that works is used.
    for style in DATE_FORMATS:
        try:
            return pd.to_datetime(text, format=style)
        except (ValueError, TypeError):
            pass
    return pd.NaT      # no style worked, so the date is missing


def convert_types(df, text_cols):
    # A number-like value looks like '1.3 hrs' or '250' (number first, letters after)
    number_pattern = r'^\s*(-?\d+(?:\.\d+)?)\s*[A-Za-z]*\s*$'
    # A date-like value looks like '04-05-26' or '08-Oct-24'
    date_pattern = r'^\s*\d{1,4}[-/.](?:\d{1,2}|[A-Za-z]{3})[-/.]\d{2,4}\s*$'

    for col in text_cols:
        values = df[col].dropna()
        share_number = values.str.match(number_pattern).mean()   # how many look like numbers
        share_date = values.str.match(date_pattern).mean()       # how many look like dates
        if share_number >= 0.90:
            # Keep only the number part
            df[col] = pd.to_numeric(df[col].str.extract(number_pattern)[0])
        elif share_date >= 0.90:
            df[col] = df[col].astype(str).str.strip().map(parse_one_date)
    return df


# ---------------------------------------------------------------------
# Step 5: impossible values become missing (they are filled in Step 6)
# ---------------------------------------------------------------------
def remove_impossible_values(df):
    for col, (low, high) in VALID_RANGE.items():
        bad = (df[col] < low) | (df[col] > high)
        df.loc[bad, col] = np.nan
    return df


# ---------------------------------------------------------------------
# Step 6: fill the missing values
# ---------------------------------------------------------------------
def fill_with_group_mode(table, col, keys, learn_rows=None):
    # Find the most common value of "col" for every group made by "keys".
    # Example: for every Model, the most common Make. Then fill the empty cells.
    learn = table if learn_rows is None else table[learn_rows]
    best = learn.groupby(keys)[col].agg(
        lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    guess = table[keys].merge(best.rename('guess').reset_index(), on=keys, how='left')['guess']
    return table[col].fillna(pd.Series(guess.to_numpy(), index=table.index))


def fill_with_group_median(table, col, keys):
    # Same idea for numbers. The middle value (median) of the group is used.
    best = table.groupby(keys)[col].median()
    guess = table[keys].merge(best.rename('guess').reset_index(), on=keys, how='left')['guess']
    return table[col].fillna(pd.Series(guess.to_numpy(), index=table.index))


def knn_fill(table, columns, k=5):
    """
    Fill missing numbers using the k most similar vehicles (KNN = k nearest neighbours).

    Idea in simple words:
      1. Put all columns on the same scale (so Mileage does not dominate Year).
      2. For a vehicle with a missing value, measure the distance to every other vehicle
         that HAS that value. Distance = square root of the sum of (difference)^2,
         using only the columns that both vehicles have.
      3. Take the k closest vehicles and use the average of their values.
    """
    data = table[columns].to_numpy(dtype=float)
    mean = np.nanmean(data, axis=0)
    # ddof=1 gives the sample standard deviation (same as pandas std)
    std = np.nanstd(data, axis=0, ddof=1)
    scaled = (data - mean) / std                       # every column now has mean 0 and std 1
    seen = ~np.isnan(scaled)                           # True where a value exists
    n_rows, n_cols = scaled.shape
    filled = scaled.copy()

    for i in range(n_rows):
        for j in range(n_cols):
            if seen[i, j]:
                continue                               # this value exists, nothing to fill
            # Possible neighbours: other rows that have column j
            donors = np.where(seen[:, j])[0]
            # Columns that vehicle i has, for every donor
            both = seen[i] & seen[donors]              # shape: (number of donors, columns)
            diff = np.where(both, scaled[i] - np.nan_to_num(scaled[donors]), 0.0)
            squared = (diff ** 2).sum(axis=1)
            count = both.sum(axis=1)
            # If only some columns could be compared, scale the distance up
            # (this is the usual rule for "distance with missing values")
            distance = np.sqrt(squared * n_cols / np.maximum(count, 1))
            distance[count == 0] = np.inf              # nothing to compare -> never a neighbour
            nearest = donors[np.argsort(distance, kind='stable')[:k]]
            filled[i, j] = scaled[nearest, j].mean()

    result = filled * std + mean                       # back to the real scale
    return pd.DataFrame(result, columns=columns, index=table.index)


def fill_missing_values(df):
    # (a) Missing on purpose. A missing 2nd symptom just means "there was no 2nd symptom".
    df['Symptom_2'] = df['Symptom_2'].fillna('No_Symptom')
    df['Symptom_3'] = df['Symptom_3'].fillna('No_Symptom')
    df['Followup_Question_2'] = df['Followup_Question_2'].fillna('No_Followup')
    df['Followup_Answer_2'] = df['Followup_Answer_2'].fillna('No_Followup')
    df['OBD_Code'] = df['OBD_Code'].fillna('No_Code')

    # (b) Text columns: use the most common value of a logical group.
    # One Model belongs to one Make, one City belongs to one State, and so on.
    df['Make'] = fill_with_group_mode(df, 'Make', ['Model'])
    df['Registration_State'] = fill_with_group_mode(
        df, 'Registration_State', ['City'], learn_rows=df['City'] != 'Unknown')
    df['Model'] = fill_with_group_mode(df, 'Model', ['Make', 'Vehicle_Type', 'Engine_Displacement_CC'])
    df['Model'] = fill_with_group_mode(df, 'Model', ['Make', 'Vehicle_Type'])
    df['Model'] = fill_with_group_mode(df, 'Model', ['Vehicle_Type'])
    df['Make'] = fill_with_group_mode(df, 'Make', ['Model'])        # Make again, Model is now known
    df['Fuel'] = fill_with_group_mode(df, 'Fuel', ['Model', 'Engine_Displacement_CC'])

    # Last choice: the most common value, or 'Unknown' where "most common" makes no sense
    for col in ['Fuel', 'Transmission', 'Owner_Number', 'Registration_State', 'Model', 'Make']:
        df[col] = df[col].fillna(df[col].mode().iloc[0])
    for col in ['Insurance_Status', 'Service_History', 'City']:
        df[col] = df[col].fillna('Unknown')

    # (c) Number columns
    # Engine size and fuel efficiency: median of the same Model + Fuel, then wider groups
    df['Engine_Displacement_CC'] = fill_with_group_median(df, 'Engine_Displacement_CC', ['Model', 'Fuel'])
    df['Engine_Displacement_CC'] = fill_with_group_median(df, 'Engine_Displacement_CC', ['Model'])
    df['Engine_Displacement_CC'] = df['Engine_Displacement_CC'].fillna(df['Engine_Displacement_CC'].median())
    df['Fuel_Efficiency_kmpl'] = fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Model', 'Fuel'])
    df['Fuel_Efficiency_kmpl'] = fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Fuel'])
    df['Fuel_Efficiency_kmpl'] = df['Fuel_Efficiency_kmpl'].fillna(df['Fuel_Efficiency_kmpl'].median())

    # Year and Mileage: KNN fill (k = 5) written by hand above
    filled = knn_fill(df, KNN_COLUMNS, k=5)
    df['Year'] = filled['Year'].round()
    df['Mileage_KM'] = filled['Mileage_KM'].round()

    # Repair time: median of the same Diagnosis. Rating: median of all.
    df['Estimated_Repair_Time_Hours'] = fill_with_group_median(df, 'Estimated_Repair_Time_Hours', ['Diagnosis'])
    df['Estimated_Repair_Time_Hours'] = df['Estimated_Repair_Time_Hours'].fillna(
        df['Estimated_Repair_Time_Hours'].median())
    df['Customer_Rating'] = df['Customer_Rating'].fillna(df['Customer_Rating'].median())

    # Whole-number columns get the whole-number type
    for col in ['Year', 'Mileage_KM', 'Engine_Displacement_CC', 'Customer_Rating']:
        df[col] = df[col].astype(int)
    return df


# ---------------------------------------------------------------------
# Run all steps one after the other
# ---------------------------------------------------------------------
def clean_all(raw):
    df = raw.copy()                       # the raw data is never changed
    df = remove_repeated_rows(df)
    # Text columns = all columns that are not numbers
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = tidy_text(df, text_cols)
    df = fix_dash_and_unknown(df, text_cols)
    df = convert_types(df, text_cols)
    df = remove_impossible_values(df)
    df = fill_missing_values(df)
    return df


if __name__ == '__main__':
    raw = pd.read_csv('data/vehicle_diagnostic_dataset_v2.csv')
    clean = clean_all(raw)
    clean.to_csv('data/vehicle_diagnostic_clean.csv', index=False)
    print('Raw shape  :', raw.shape)
    print('Clean shape:', clean.shape)
    print('Missing values left:', int(clean.isna().sum().sum()))
