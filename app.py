import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Sales Forecasting", page_icon="📈", layout="wide")
st.title("📈 Sales Forecasting Dashboard")
st.caption("Explore historical sales and generate a six-month forecast.")
rng = np.random.default_rng(7)
dates = pd.date_range("2022-01-01", periods=36, freq="MS")
sales = 9000 + np.arange(36)*85 + 500*np.sin(2*np.pi*dates.month.to_numpy()/12) + rng.normal(0,350,36)
df = pd.DataFrame({"Date": dates, "Sales": np.maximum(sales,0).round(2)})
upload = st.file_uploader("Optional CSV (Date, Sales)", type="csv")
if upload:
    df = pd.read_csv(upload)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Sales"] = pd.to_numeric(df["Sales"])
    df = df.dropna(subset=["Date","Sales"]).sort_values("Date")
df["month"] = df.Date.dt.month; df["year"] = df.Date.dt.year; df["time_index"] = np.arange(len(df))
X,y = df[["month","year","time_index"]], df.Sales; cut = max(2,int(len(df)*.8))
model = RandomForestRegressor(n_estimators=250, random_state=42).fit(X.iloc[:cut],y.iloc[:cut]); pred = model.predict(X.iloc[cut:])
c1,c2,c3 = st.columns(3); c1.metric("Records",len(df)); c2.metric("MAE",f"{mean_absolute_error(y.iloc[cut:],pred):,.0f}"); c3.metric("RMSE",f"{mean_squared_error(y.iloc[cut:],pred)**.5:,.0f}")
future_dates = pd.date_range(df.Date.max()+pd.offsets.MonthBegin(1),periods=6,freq="MS")
future = pd.DataFrame({"month":future_dates.month,"year":future_dates.year,"time_index":np.arange(len(df),len(df)+6)})
forecast = RandomForestRegressor(n_estimators=250,random_state=42).fit(X,y).predict(future)
chart = pd.DataFrame({"Actual":list(y)+[np.nan]*6,"Forecast":[np.nan]*len(y)+list(forecast)},index=pd.DatetimeIndex(list(df.Date)+list(future_dates)))
st.line_chart(chart)
st.dataframe(pd.DataFrame({"Date":future_dates,"Forecast Sales":forecast.round(2)}),hide_index=True,use_container_width=True)
