from massive import RESTClient
import pandas as pd
import os
from dotenv import  load_dotenv

load_dotenv()
api_key  = os.getenv("API_KEY")
API_KEY = api_key

# Define the stocks and their corresponding company names for formatting directories
stocks_mapping = {
    "AAPL": "apple",
    "MSFT": "microsoft",
    "BABA": "alibaba",
    "TSLA": "tesla",
    "NVDA": "nvidia",
}

from_ = "2024-01-01"
to = "2026-03-01"

client = RESTClient(api_key=API_KEY)

# Get the project root directory (which is 3 levels up from Stock_Api.py)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
data_root = os.path.join(project_root, "data")

for ticker, company in stocks_mapping.items():
    print(f"Fetching data for {ticker} ({company})...")
    aggs = []
    try:
        for bar in client.list_aggs(
            ticker=ticker,
            multiplier=1,
            timespan="day",
            from_=from_,
            to=to,
            limit=50000,
        ):
            aggs.append(bar)
            
        if not aggs:
            print(f"No data found for {ticker}.")
            print("-" * 50)
            continue
            
        df_stock = pd.DataFrame([a.__dict__ for a in aggs])
        
        # Build save directory: data/{company}/stock/
        save_dir = os.path.join(data_root, company, "stock")
        os.makedirs(save_dir, exist_ok=True)
        
        # Save to csv
        save_path = os.path.join(save_dir, f"{ticker}_stocks.csv")
        df_stock.to_csv(save_path, index=False)
        
        print(f"Saved {len(df_stock)} rows to {save_path}")
        print(df_stock.head())
        print("-" * 50)
        
    except Exception as e:
        print(f"Failed to fetch data for {ticker}: {e}")
        print("-" * 50)