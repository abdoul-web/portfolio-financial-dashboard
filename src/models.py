import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import joblib
from pathlib import Path

def detect_anomalies(features: pd.DataFrame) -> pd.Series:
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    model = IsolationForest(contamination=0.05, random_state=42)
    preds = model.fit_predict(X)

    anomalies = pd.Series(preds, index=features.index)
    anomalies = anomalies.map({1: 0, -1: 1})  # 1 = anomalie
    return anomalies

def detect_market_regime(features: pd.DataFrame, n_regimes=3) -> pd.Series:
    scaler = StandardScaler()
    X = scaler.fit_transform(features)

    gmm = GaussianMixture(n_components=n_regimes, random_state=42)
    labels = gmm.fit_predict(X)

    regimes = pd.Series(labels, index=features.index)
    return regimes

def save_models(anomaly_model, regime_model, scaler):
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    joblib.dump(anomaly_model, "data/processed/anomaly_model.pkl")
    joblib.dump(regime_model, "data/processed/regime_model.pkl")
    joblib.dump(scaler, "data/processed/scaler.pkl")
    print("Modeles sauvegardes.")

if __name__ == "__main__":
    features = pd.read_parquet("data/processed/prices.parquet")
    returns = pd.read_parquet("data/processed/returns.parquet")

    from features import compute_features
    feats = compute_features(returns, features)

    anomalies = detect_anomalies(feats)
    regimes = detect_market_regime(feats)

    print(f"Anomalies detectees : {anomalies.sum()} jours sur {len(anomalies)}")
    print(f"Regimes : {regimes.value_counts().to_dict()}")