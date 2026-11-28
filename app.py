from pathlib import Path
import pandas as pd
import streamlit as st
from models import forecast

st.set_page_config(page_title='Product Intelligence', layout='wide')
st.title('Product Intelligence & Forecasting')
st.caption('Olist historical marketplace data | illustrative scenario planning')
cols = ['customers','orders','revenue']
labels = ['Daily purchasing customers','Daily delivered orders','Daily payment volume (BRL)']
df = pd.read_csv(Path(__file__).with_name('daily_kpis.csv'), parse_dates=['date']).set_index('date')
kind = st.sidebar.selectbox('Forecast model', ['LSTM','Transformer'])
horizon = st.sidebar.selectbox('Forecast days', [7,14,30], index=1)
uplift = st.sidebar.slider('Assumed feature-release demand uplift (%)', -20, 30, 0)
price = st.sidebar.slider('Assumed price change (%)', -20, 20, 0)
elasticity = st.sidebar.slider('Assumed price elasticity', 0.0, 2.0, 1.0, 0.1)

@st.cache_data(show_spinner='Training forecasting model...')
def run(kind, horizon):
    return forecast(df[cols].values, kind, horizon)

pred, rmse, base = run(kind, horizon)
dates = pd.date_range(df.index[-1]+pd.Timedelta(days=1), periods=horizon)
normal = pd.DataFrame(pred, index=dates, columns=cols)
scenario = normal.copy()
demand = max(0, (1+uplift/100)*(1-elasticity*price/100))
scenario[['customers','orders']] *= demand
scenario['revenue'] *= demand*(1+price/100)
st.subheader('Projected daily averages')
for c,k,label in zip(st.columns(3),cols,labels):
    c.metric(label, f'{scenario[k].mean():,.1f}', f'{scenario[k].mean()-normal[k].mean():+,.1f} vs forecast')
for k,label in zip(cols,labels):
    st.subheader(label)
    chart = pd.concat([df[k].tail(60).rename('Historical'),normal[k].rename('Forecast'),scenario[k].rename('Scenario')],axis=1)
    st.line_chart(chart)
st.subheader('Holdout model evaluation (one-day-ahead RMSE)')
st.dataframe(pd.DataFrame({'KPI':labels,kind:rmse,'Previous-day baseline':base}),hide_index=True)
st.info('Scenarios apply assumed demand and pricing effects to forecasts; they are not learned causal effects. Purchasing customers are not registrations or active app users. Payment volume includes amounts paid by customers, not platform net revenue. Forecast dates follow the historical dataset, not today.')
