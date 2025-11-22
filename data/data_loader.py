import pandas as pd
import yfinance as yf

from config import DataConfig

class DataLoader:
    """Downloads historical price data from Yahoo finance"""

    def __init__(self,data_config):
        self.data_config = data_config  
        self.ticker = data_config.ticker
        self.period = data_config.period
        self.interval = data_config.interval
    
    def load_data(self) -> pd.DataFrame:
        ticker = self.data_config.ticker
        df = yf.download(
            self.ticker,
            period=self.period,
            interval=self.interval,
            progress=False,
        )

        if df.empty:
            raise ValueError("Yahoo Finance returned no data.")

        # FIX MULTIINDEX COLUMNS
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0] for c in df.columns]   # flatten to ['Close','High','Low','Open','Volume']

        return df

    
