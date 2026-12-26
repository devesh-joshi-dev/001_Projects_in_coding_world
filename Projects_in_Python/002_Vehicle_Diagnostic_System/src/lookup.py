"""
lookup.py
---------
Tables that give extra facts about a diagnosis:
  - system, part, OBD code, severity, urgency, suggested action
        (in this data they are FIXED for every diagnosis - checked in the tests)
  - repair time range (lowest, middle, highest value seen for that diagnosis)
  - cost range (from parts_repair_price_reference.csv, by part and car segment)

IMPORTANT ASSUMPTION: the price file has 3 price levels (Budget, Mid, Premium).
The data has no "segment" column, so we choose the segment from the car Make.
This rule is OUR OWN assumption. It is written in SEGMENT_OF_MAKE and can be changed.
"""

import pandas as pd

SEGMENT_OF_MAKE = {
    'Maruti Suzuki': 'Budget', 'Tata': 'Budget', 'Renault': 'Budget',
    'Hyundai': 'Mid', 'Kia': 'Mid', 'Honda': 'Mid', 'Toyota': 'Mid', 'Ford': 'Mid', 'Mahindra': 'Mid',
    'Volkswagen': 'Premium', 'Skoda': 'Premium', 'Jeep': 'Premium',
}

FIXED_COLUMNS = ['System_Category', 'Likely_Part_Affected', 'OBD_Code',
                 'Severity_Level', 'Urgency_Status', 'Suggested_Action']


def diagnosis_table(df):
    # One row per diagnosis with its fixed facts and its repair time range
    facts = df.groupby('Diagnosis')[FIXED_COLUMNS].first()
    hours = df.groupby('Diagnosis')['Estimated_Repair_Time_Hours'].agg(
        repair_min='min', repair_median='median', repair_max='max')
    return facts.join(hours)


def load_prices(path='data/parts_repair_price_reference.csv'):
    return pd.read_csv(path)


def cost_range(prices, part, make):
    """
    Returns the price row for this part and the segment of this car make,
    or None if the part is not in the price file.
    """
    segment = SEGMENT_OF_MAKE.get(make, 'Mid')       # an unknown make is treated as Mid
    row = prices[(prices['Part_Component'] == part) & (prices['Vehicle_Segment'] == segment)]
    if len(row) == 0:
        return None
    row = row.iloc[0]
    return {'segment': segment,
            'oem_price': int(row['OEM_Price_INR']),
            'aftermarket_price': int(row['Aftermarket_Price_INR']),
            'labour': int(row['Labour_Cost_INR']),
            'total_min': int(row['Typical_Total_Cost_Min_INR']),
            'total_max': int(row['Typical_Total_Cost_Max_INR'])}
