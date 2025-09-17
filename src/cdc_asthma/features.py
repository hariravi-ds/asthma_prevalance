import numpy as np
import pandas as pd
from .config import outcome_col


def build_feature_table(data):
    lat_lon = data[['StateDesc', 'LocationName', 'LocationID',
                    'Latitude', 'Longitude']].drop_duplicates()

    # Cyclical encoding
    lat_lon['lat_sin'] = np.sin(np.radians(lat_lon['Latitude']))
    lat_lon['lat_cos'] = np.cos(np.radians(lat_lon['Latitude']))
    lat_lon['lon_sin'] = np.sin(np.radians(lat_lon['Longitude']))
    lat_lon['lon_cos'] = np.cos(np.radians(lat_lon['Longitude']))

    tract_pv = data.pivot_table(index=['StateDesc', 'LocationName', 'LocationID'],
                                columns='MeasureId', values='Data_Value', aggfunc='sum')
    tract_pv = tract_pv.fillna(tract_pv.mean()).reset_index()

    # Target encoding for state
    state_means = tract_pv.groupby('StateDesc')[outcome_col].mean()
    tract_pv['StateDesc_encoded'] = tract_pv['StateDesc'].map(state_means)
    tract_pv = tract_pv.drop(columns=['StateDesc'])

    tract_pv = tract_pv.merge(lat_lon[['LocationName', 'LocationID', 'lat_sin', 'lat_cos', 'lon_sin', 'lon_cos']],
                              on=['LocationName', 'LocationID'], how='left')
    tract_pv.reset_index(level=0, inplace=True)
    return tract_pv
