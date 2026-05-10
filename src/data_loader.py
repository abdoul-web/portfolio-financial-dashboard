import yfinance as yf
import pandas as pd
from pathlib import Path

TICKERS = ["SPY", "QQQ", "GLD", "BND", "VNQ"]
START_DATE = "2022-01-01"

def download_data(tickers=TICKERS, start=START_DATE) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, auto_adjust=True)
    closes = raw["Close"].dropna()
    return closes

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    returns = prices.pct_change().dropna()
    return returns

def save_data(df: pd.DataFrame, name: str):
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet(f"data/processed/{name}.parquet")
    print(f"Sauvegarde : data/processed/{name}.parquet")

if __name__ == "__main__":
    prices = download_data()
    returns = compute_returns(prices)
    save_data(prices, "prices")
    save_data(returns, "returns")
    print(f"\nDonnees chargees : {prices.shape[0]} jours, {prices.shape[1]} actifs")
    print(prices.tail(3))