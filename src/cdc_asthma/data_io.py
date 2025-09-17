import pandas as pd
import numpy as np
from .config import outcome_col


def parse_geolocation(geo):
    if pd.notnull(geo):
        lat, lon = geo.replace("POINT (", "").replace(")", "").split()
        return float(lat), float(lon)
    return None, None


def load_and_clean(path):
    data = pd.read_csv(path)
    data = data[data["StateDesc"] != "United States"]
    data = data[data['DataValueTypeID'] != 'AgeAdjPrv']

    prevention_cols = data[data["Category"] ==
                           "Prevention"]["MeasureId"].unique().tolist()
    behavior_cols = data[data["Category"] ==
                         "Health Risk Behaviors"]["MeasureId"].unique().tolist()

    # Extract lat/lon
    data["Longitude"], data["Latitude"] = zip(
        *data["Geolocation"].apply(parse_geolocation))

    # Drop unnecessary columns
    drop_cols = [
        "Geolocation", "Data_Value_Footnote_Symbol", "Data_Value_Footnote",
        "Measure", "Year", "StateAbbr", "Short_Question_Text",
        "CategoryID", "Low_Confidence_Limit", "High_Confidence_Limit"
    ]
    unique_val_cols = [col for col in data.columns if data[col].nunique() == 1]
    data = data.drop(columns=drop_cols+unique_val_cols, errors="ignore")

    return data, prevention_cols, behavior_cols
