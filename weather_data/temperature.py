# ==========================================================
# WEATHER INTELLIGENCE USING N-HITS
# ==========================================================
#
# Install Required Packages:
#
# pip install neuralforecast pandas numpy requests matplotlib
#
# ==========================================================

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import calendar
from datetime import datetime

from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

import pandas as  pd
import numpy as np
import requests
from geopy.geocoders import Nominatim
from datetime import date
import torch
import lightning.pytorch as pl

from pytorch_forecasting import (
    TimeSeriesDataSet,
    TemporalFusionTransformer
)

from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from lightning.pytorch.callbacks import EarlyStopping




city = " ".join(sys.argv[1:])
def get_location(city):

    geolocator= Nominatim(user_agent="weather_app")

    location= geolocator.geocode(city)

    if location is None:
        raise Exception("Location not found")
    
    return location.latitude, location.longitude


latitude, longitude = get_location(city)


#download old data

current_date=date.today()

month=current_date.month-1
year=current_date.year

last_day=calendar.monthrange(year,month)[1]

if month == 0:
    month = 12

end_date=datetime.strptime(f"{last_day}-{month}-{year}","%d-%m-%Y").date()
start_date= current_date.replace(year=current_date.year-10)


url = "https://archive-api.open-meteo.com/v1/archive"

params={
    "latitude": latitude,
    "longitude": longitude,
    "start_date":start_date.isoformat(),
    "end_date": end_date,
    "daily": [
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "snowfall_sum"
    ],
    "timezone": "auto"
}


response= requests.get(url, params=params)

data=response.json()

daily=data["daily"]

#convert response into dtaframe

weather = pd.DataFrame({
    "date": data["daily"]["time"],
    "temp_mean": data["daily"]["temperature_2m_mean"],
    "temp_max": data["daily"]["temperature_2m_max"],
    "temp_min": data["daily"]["temperature_2m_min"],
    "rainfall": data["daily"]["precipitation_sum"],
    "snowfall": data["daily"]["snowfall_sum"]
})


weather["date"] = pd.to_datetime(weather["date"])

#print("\nDaily Weather Data:")
#print(weather.head())

# ==========================================================
# STEP 3: CONVERT DAILY DATA TO MONTHLY DATA
# ==========================================================

monthly = (
    weather
    .set_index("date")
    .resample("ME")
    .agg({
        "temp_mean": "mean",
        "temp_max": "mean",
        "temp_min": "mean",
        "rainfall": "sum",
        "snowfall": "sum"
    })
    .reset_index()
)

print("\nMonthly Aggregated Data:")
print(monthly.tail())

# ==========================================================
# STEP 4: PREPARE DATA FOR NHITS
# ==========================================================

df = monthly[["date", "temp_mean"]].copy()

df.rename(columns={
    "date": "ds",
    "temp_mean": "y"
}, inplace=True)

df["unique_id"] = "temperature"

df = df[["unique_id", "ds", "y"]]

#print("\nNHITS Input Format:")
#print(df.head())

# ==========================================================
# STEP 5: DEFINE NHITS MODEL
# ==========================================================

model = NHITS(
    h=9,                   # Forecast next 6 months
    input_size=72,         # Previous 60 months (5 years)
    max_steps=2000,
    batch_size=32,
    learning_rate=1e-3
)

nf = NeuralForecast(
    models=[model],
    freq="ME"
)

# ==========================================================
# STEP 6: TRAIN MODEL
# ==========================================================

print("\nTraining NHITS model...")

nf.fit(df=df)

print("Training completed.")

# ==========================================================
# STEP 7: FORECAST FUTURE MONTHS
# ==========================================================

forecast = nf.predict()

forecast = forecast.reset_index()
forecast["location"]=city
forecast["NHITS"]=forecast["NHITS"].round(2)
forecast["NHITS"]= forecast["NHITS"].astype(str)
temp_forecast=pd.DataFrame(forecast)

BASE_DIR = Path(__file__).resolve().parent
path=BASE_DIR/"data"/city


path.mkdir(parents=True, exist_ok=True)

# Create CSV file path
file_path = path / "temp_data.csv"

# Save CSV
temp_forecast.to_csv(file_path, index=False)


# Generate future month labels

