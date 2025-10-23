# ===============================================
# Enhanced Neural Network Regressor for Product Price Prediction
# ===============================================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
from config import *


# -------------------------
# Enhanced Neural Network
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
# Training Function
# -------------------------
def train_nn_enhanced(X_train, y_train, X_val, y_val,
                      epochs=100, batch_size=64, lr=5e-4,
                      use_log_target=True, scale_embeddings=True,
                      patience=10):

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Training on {device}")

    # -------------------------
    # Scale embeddings if needed
    # -------------------------
    scaler = None
    if scale_embeddings:
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # ✅ Save the fitted scaler for future inference
        joblib.dump(scaler, "scaler_embeddings.pkl")
        print("💾 Saved scaler as scaler_embeddings.pkl")

    # Convert to torch tensors
    X_tr_t = torch.from_numpy(X_train).float().to(device)
    y_tr_t = torch.from_numpy(y_train.reshape(-1, 1)).float().to(device)
    X_val_t = torch.from_numpy(X_val).float().to(device)
    y_val_t = torch.from_numpy(y_val.reshape(-1, 1)).float().to(device)

    if use_log_target:
        y_tr_t = torch.log1p(y_tr_t)
        y_val_t = torch.log1p(y_val_t)

    train_ds = TensorDataset(X_tr_t, y_tr_t)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = PriceNetEnhanced(X_train.shape[1]).to(device)
    criterion = nn.SmoothL1Loss()  # Huber loss
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    best_val_loss = np.inf
    early_stop_counter = 0

    # -------------------------
    # Training loop
    # -------------------------
    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = criterion(val_preds, y_val_t).item()

        scheduler.step(val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            early_stop_counter = 0
            best_model_state = model.state_dict()
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("⏹ Early stopping triggered")
                break

    # Load best model
    model.load_state_dict(best_model_state)

    # -------------------------
    # Evaluation
    # -------------------------
    model.eval()
    with torch.no_grad():
        preds = model(X_val_t).cpu().numpy()
        if use_log_target:
            preds = np.expm1(preds)
        preds = preds.flatten()

    mae = mean_absolute_error(y_val, preds)
    rmse = mean_squared_error(y_val, preds, squared=False)
    r2 = r2_score(y_val, preds)

    print("\n📊 Enhanced Neural Network Performance:")
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    # Residual Plot
    residuals = y_val - preds
    plt.figure(figsize=(6,4))
    plt.scatter(y_val, residuals, alpha=0.5)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("True Prices")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")
    plt.show()

    # Predicted vs Actual Distribution
    plt.figure(figsize=(6,4))
    plt.hist(y_val, bins=50, alpha=0.5, label="Actual")
    plt.hist(preds, bins=50, alpha=0.5, label="Predicted")
    plt.legend()
    plt.title("Predicted vs Actual Distribution")
    plt.show()

    return model, preds


# -------------------------
# Main Execution
# -------------------------
def main():
    print("📂 Loading embeddings...")
    X = np.load(TRAIN_EMB_PATH)
    y = np.load(Y_TRAIN_PATH)
    print(f"✅ Loaded: {X.shape[0]} samples, {X.shape[1]} features")

    # Train/Validation split
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Train Enhanced NN
    nn_model, nn_preds = train_nn_enhanced(
        X_tr, y_tr, X_val, y_val,
        epochs=100,
        batch_size=64,
        lr=5e-4,
        use_log_target=True,
        scale_embeddings=True,
        patience=10
    )

    # Save model
    torch.save(nn_model.state_dict(), os.path.join(MODEL_PATH.replace(".pkl", "_nn_enhanced.pth")))
    print("💾 Saved Enhanced PyTorch NN model.")

if __name__ == "__main__":
    main()
