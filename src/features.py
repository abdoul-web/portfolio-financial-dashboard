import pandas as pd
import numpy as np

def compute_features(returns: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)

    for ticker in returns.columns:
        r = returns[ticker]
        p = prices[ticker]

        # Rendement et volatilite glissants
        features[f"{ticker}_return_21d"] = r.rolling(21).mean()
        features[f"{ticker}_vol_21d"] = r.rolling(21).std()

        # Momentum
        features[f"{ticker}_momentum_63d"] = p / p.shift(63) - 1

        # Drawdown
        rolling_max = p.rolling(252, min_periods=1).max()
        features[f"{ticker}_drawdown"] = p / rolling_max - 1

    # Correlation moyenne du portefeuille (fenetre 63 jours)
    rolling_corr = returns.rolling(63).corr()
    mean_corr = rolling_corr.groupby(level=0).apply(
        lambda x: x.values[np.triu_indices(len(returns.columns), k=1)].mean()
    )
    features["portfolio_avg_corr"] = mean_corr

    return features.dropna()

if __name__ == "__main__":
    prices = pd.read_parquet("data/processed/prices.parquet")
    returns = pd.read_parquet("data/processed/returns.parquet")
    features = compute_features(returns, prices)
    print(f"Features : {features.shape[1]} colonnes, {features.shape[0]} lignes")
    print(features.tail(3))