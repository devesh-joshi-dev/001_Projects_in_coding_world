"""
Tests for src/cleaning.py

Run with:   python tests/test_cleaning.py
(pytest also works:  pytest tests/)

Part A checks that the cleaned data is sensible.
Part B checks our hand-written KNN fill against the scikit-learn library.
The library is used ONLY here, as a second opinion.
"""
import sys
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
from src import cleaning as C


def load_steps_before_fill():
    # Run the cleaning steps one by one, and stop just before the "fill" step
    df = pd.read_csv('data/vehicle_diagnostic_dataset_v2.csv')
    df = C.remove_repeated_rows(df)
    text_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = C.tidy_text(df, text_cols)
    df = C.fix_dash_and_unknown(df, text_cols)
    df = C.convert_types(df, text_cols)
    df = C.remove_impossible_values(df)
    return df


def test_clean_data_is_sensible():
    raw = pd.read_csv('data/vehicle_diagnostic_dataset_v2.csv')
    clean = C.clean_all(raw)
    assert clean.shape == (5911, 36)                 # 89 repeated rows were removed
    assert clean.isna().sum().sum() == 0             # no missing value is left
    assert clean['Record_ID'].is_unique              # every record appears once
    assert clean['Diagnosis'].nunique() == 35        # all 35 diagnoses are still there
    for col, (low, high) in C.VALID_RANGE.items():   # every number is in its possible range
        assert clean[col].between(low, high).all(), col
    # Logic checks: the filled data must still follow real-life rules
    assert (clean.groupby('Model')['Make'].nunique() == 1).all()
    known_city = clean[clean['City'] != 'Unknown']
    assert (known_city.groupby('City')['Registration_State'].nunique() == 1).all()
    print('Part A passed: the clean data is sensible')


def test_knn_matches_library():
    from sklearn.impute import KNNImputer
    from sklearn.metrics.pairwise import nan_euclidean_distances

    df = load_steps_before_fill()
    # The same two earlier fills that happen before KNN in the real pipeline
    df['Engine_Displacement_CC'] = C.fill_with_group_median(df, 'Engine_Displacement_CC', ['Model', 'Fuel'])
    df['Engine_Displacement_CC'] = C.fill_with_group_median(df, 'Engine_Displacement_CC', ['Model'])
    df['Engine_Displacement_CC'] = df['Engine_Displacement_CC'].fillna(df['Engine_Displacement_CC'].median())
    df['Fuel_Efficiency_kmpl'] = C.fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Model', 'Fuel'])
    df['Fuel_Efficiency_kmpl'] = C.fill_with_group_median(df, 'Fuel_Efficiency_kmpl', ['Fuel'])
    df['Fuel_Efficiency_kmpl'] = df['Fuel_Efficiency_kmpl'].fillna(df['Fuel_Efficiency_kmpl'].median())
    table = df[C.KNN_COLUMNS]

    ours = C.knn_fill(table, C.KNN_COLUMNS, k=5)

    mean, std = table.mean(), table.std()
    scaled = (table - mean) / std
    library = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(scaled),
                           columns=table.columns, index=table.index) * std.values + mean.values

    missing = table.isna()
    differs = (np.abs(ours - library) > 1e-6) & missing
    total = int(missing.to_numpy().sum())
    wrong = int(differs.to_numpy().sum())

    # When the 5th and the 6th nearest vehicles are EXACTLY equally far,
    # both choices are equally correct, and the two codes may pick differently.
    # So every difference must be such a tie.
    distances = nan_euclidean_distances(scaled.to_numpy(), scaled.to_numpy())
    not_ties = 0
    for i, j in np.argwhere(differs.to_numpy()):
        donors = np.where(table.iloc[:, j].notna().to_numpy())[0]
        d = np.sort(distances[i, donors[donors != i]])
        if abs(d[4] - d[5]) > 1e-9:
            not_ties += 1
    print(f'Part B: {total} filled cells, {total - wrong} equal to the library, '
          f'{wrong} differ, of those {not_ties} are NOT ties')
    assert not_ties == 0


if __name__ == '__main__':
    test_clean_data_is_sensible()
    test_knn_matches_library()
    print('All tests passed')
