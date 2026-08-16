import numpy as np
import pandas as pd

# ! reading, processing, normalization and saving data in normalized_data.csv

def normalize(data, num_continuous_cols=4):
    """
    Standardizes numerical data, turning the entries in Z-scores(except the OHE months)
    
    Returns:
        - normalized matrix(Z-scores)
        - median vector(to decipher final temps) 
        - standard deviation vector(to decipher final temps) 
    """

    #copy data to avoid coruption
    data_norm = data.copy()
    
    #separating PRCP TAVG TMIN TMAX fron OHE 
    continuous = data_norm[:, :num_continuous_cols]
    
    means = np.mean(continuous, axis=0)
    stds = np.std(continuous, axis=0)
    
    # protection against division by zero
    stds[stds == 0] = 1e-8
    
    # in place Z-score normalization
    data_norm[:, :num_continuous_cols] = (continuous - means) / stds
    
    return data_norm, means, stds

def process_data(ifilename:str = "romania_weather.csv", ofilename:str = "normalized_data.csv"):

    df = pd.read_csv(ifilename)
   
    # every temp under -45 is impossible and represents a sentinel value
    for col in ['TAVG', 'TMAX', 'TMIN']:
        df.loc[df[col] < -45.0, col] = np.nan

    # precipitations cant be negative
    df.loc[df['PRCP'] < 0.0, 'PRCP'] = np.nan
  
    df['DATE'] = pd.to_datetime(df['DATE'])
    df = df.sort_values('DATE')

    # in case any TAVG or PRCP is NaN
    df['PRCP'] = df['PRCP'].fillna(0.0)
    df['TAVG'] = df['TAVG'].fillna((df['TMAX'] + df['TMIN']) / 2)

    # deletes line if one element of the subset is not a number(nan)
    df = df.dropna(subset=['TAVG', 'TMAX', 'TMIN'])

    # get average from each meteorological station from one date at a time
    df_daily = df.groupby('DATE')[['PRCP', 'TAVG', 'TMAX', 'TMIN']].mean().reset_index()

    df_daily['MONTH'] = df_daily['DATE'].dt.month
    months_ohe = pd.get_dummies(df_daily['MONTH'], prefix='M', dtype=float)
    final_features = pd.concat([df_daily[['PRCP', 'TAVG', 'TMAX', 'TMIN']], months_ohe], axis=1)

    meteo_data = final_features.to_numpy()

    meteo_data, median, deviation = normalize(meteo_data)

    with open(ofilename, 'w') as f:
        f.write(f"# MEANS: {median.tolist()}\n")  # folosește vectorul de medii reale
        f.write(f"# STDS: {deviation.tolist()}\n")

    with open(ofilename, 'ab') as f:
        np.savetxt(f, meteo_data, delimiter=",")
    

