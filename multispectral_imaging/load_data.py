import pandas as pd

def load_hydresgeo():
    data_path = path = "https://raw.githubusercontent.com/felixriese/hyperspectral-soilmoisture-dataset/master/soilmoisture_dataset.csv"
    df = pd.read_csv(data_path, index_col=0)
    #wavelengths = [475, 560, 668, 717, 842]
    #bandwidths = [32, 27, 14, 12, 57]
    closest_wavelengths = [474, 558, 666, 718, 842] # could use 558/562, 666/668
    df = df[["soil_moisture"] + [str(w) for w in closest_wavelengths]]

    return df