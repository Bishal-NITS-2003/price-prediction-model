# ===============================================
# sample_code.py
# Final Neural Network Prediction Script
# ===============================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from config import *


# -------------------------
# Neural Network Definition (must match training)
# -------------------------
class PriceNetEnhanced(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        return self.net(x)


# -------------------------
# Prediction Function
# -------------------------
def predict_prices(model, X_test, scaler, device, use_log_target=True):
    """Run predictions on scaled test embeddings."""
    # Scale embeddings (same as training)
    X_scaled = scaler.transform(X_test)

    # Convert to tensor
    X_t = torch.from_numpy(X_scaled).float().to(device)

    # Predict
    model.eval()
    with torch.no_grad():
        preds = model(X_t).cpu().numpy().flatten()

    # Inverse log-transform if used during training
    if use_log_target:
        preds = np.expm1(preds)

    # Ensure non-negative predictions
    preds = np.clip(preds, 0, None)

    return preds


# -------------------------
# Main Execution
# -------------------------
if __name__ == "__main__":
    print("📘 Loading test data and model...")

    # Load test CSV
    test = pd.read_csv(os.path.join("dataset", "test.csv"))

    # Load embeddings
    X_test = np.load(TEST_EMB_PATH)
    print(f"✅ Loaded embeddings: {X_test.shape}")

    # Load scaler (saved during training)
    scaler_path = "scaler_embeddings.pkl"
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print("✅ Loaded saved MinMaxScaler.")
    else:
        raise FileNotFoundError("❌ scaler_embeddings.pkl not found. Please run training first.")

    # Initialize model and load weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PriceNetEnhanced(input_dim=X_test.shape[1]).to(device)

    model_path = MODEL_PATH.replace(".pkl", "_nn_enhanced.pth")
    if os.path.exists(model_path):
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✅ Loaded model weights from {model_path}")
    else:
        raise FileNotFoundError("❌ Trained model not found. Please train before predicting.")

    # Check shape mismatch
    if X_test.shape[0] != len(test):
        print(f"⚠️ Warning: embeddings ({X_test.shape[0]}) != test samples ({len(test)})")
        test_valid = test.iloc[: X_test.shape[0]].copy()
    else:
        test_valid = test.copy()

    # -------------------------
    # Generate predictions
    # -------------------------
    print("🚀 Generating predictions using Neural Network...")
    preds = predict_prices(model, X_test, scaler, device=device, use_log_target=True)

    test_valid["price"] = preds

    # Handle missing rows (if any)
    if len(test_valid) < len(test):
        missing_rows = test.iloc[len(test_valid):].copy()
        missing_rows["price"] = 0.0
        test_valid = pd.concat([test_valid, missing_rows], ignore_index=True)

    # Save output
    output_df = test_valid[["sample_id", "price"]]
    output_path = os.path.join("dataset", "test_out.csv")
    output_df.to_csv(output_path, index=False)

    print(f"✅ Predictions saved to {output_path}")
    print(f"📊 Total predictions: {len(output_df)}")
    print(output_df.head(10))
