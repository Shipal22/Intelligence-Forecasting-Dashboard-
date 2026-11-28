from pathlib import Path
import pandas as pd


def prepare(folder):
    folder = Path(folder)
    orders = pd.read_csv(folder / 'olist_orders_dataset.csv', parse_dates=['order_purchase_timestamp'])
    customers = pd.read_csv(folder / 'olist_customers_dataset.csv')
    payments = pd.read_csv(folder / 'olist_order_payments_dataset.csv')
    payments = payments.groupby('order_id', as_index=False)['payment_value'].sum()
    data = orders.query("order_status == 'delivered'").merge(customers[['customer_id', 'customer_unique_id']], on='customer_id', validate='many_to_one').merge(payments, on='order_id', validate='one_to_one')
    data = data.set_index('order_purchase_timestamp').sort_index().loc['2017-01-01':'2018-08-31']
    daily = data.resample('D').agg(customers=('customer_unique_id','nunique'), orders=('order_id','nunique'), revenue=('payment_value','sum'))
    return daily.reset_index().rename(columns={'order_purchase_timestamp':'date'})

if __name__ == '__main__':
    import sys
    prepare(sys.argv[1] if len(sys.argv)>1 else '.').to_csv(Path(__file__).with_name('daily_kpis.csv'), index=False)
