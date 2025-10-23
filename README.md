# 🧠 Smart Product Pricing Prediction

### 📈 Predicting Product Prices Using Deep Learning & CLIP-based Feature Extraction

This project builds an **end-to-end machine learning system** that predicts product prices by combining **image and text embeddings** using **OpenAI’s CLIP model** and a **Neural Network Regressor**. The goal is to enable **data-driven pricing insights** for e-commerce platforms — improving decision-making for product listing, promotions, and demand forecasting.

---

## 🚀 Key Features

* **CLIP-based Embeddings:** Extracts visual and textual representations from product images, titles, and descriptions to form a unified feature space.
* **Feature Engineering:** Combined and scaled multi-modal embeddings to improve feature quality and model stability.
* **Neural Network Regressor:** Built and trained a deep learning model (PyTorch) with dropout, batch normalization, and early stopping to predict product prices.
* **Model Comparison:** Benchmarked performance against **XGBoost** and **LightGBM**, using MAE, RMSE, and R² for evaluation.
* **End-to-End Pipeline:** Includes data preprocessing, embedding extraction, model training, evaluation, and inference with support for `.pth` model loading.

---

## 🧩 Tech Stack

| Category                     | Tools / Libraries           |
| ---------------------------- | --------------------------- |
| **Language**                 | Python                      |
| **Deep Learning**            | PyTorch                     |
| **Feature Extraction**       | CLIP (OpenAI)               |
| **Gradient Boosting Models** | XGBoost, LightGBM           |
| **Data Processing**          | NumPy, Pandas, Scikit-learn |
| **Visualization**            | Matplotlib                  |
| **Evaluation Metrics**       | MAE, RMSE, R²               |
| **Environment**              | Jupyter / VSCode            |

---

## ⚙️ Project Workflow

1. **Data Preparation**

   * Load product metadata (title, description, image paths, and price).
   * Clean text fields and handle missing entries.

2. **Feature Extraction**

   * Generate **CLIP embeddings** for both image and text data.
   * Combine visual and textual vectors into unified product embeddings.

3. **Model Training**

   * Train enhanced neural network (`PriceNetEnhanced`) with scaled features and log-transformed targets.
   * Use **SmoothL1Loss**, **Adam optimizer**, and **learning rate scheduler** for robust convergence.
   * Early stopping to prevent overfitting.

4. **Model Evaluation**

   * Evaluate on validation split using MAE, RMSE, and R² metrics.
   * Visualize residuals and predicted vs actual distributions.

5. **Inference (sample_code.py)**

   * Load saved `.pth` model and scaler.
   * Process new samples and output predicted prices in original currency scale.

---

## 📊 Results

| Metric   | Score |
| -------- | ----- |
| **MAE**  | 12.06 |
| **RMSE** | 33.63 |
| **R²**   | 0.29  |

➡️ *Demonstrated solid generalization and interpretability on real-world multi-modal pricing data.*

---

## 🧠 Insights

* Price prediction improved significantly when **text and image embeddings were combined**, capturing both aesthetic and semantic cues.
* **Log-scaling** of targets stabilized training and produced realistic price predictions.
* Feature scaling and embedding normalization were critical to preventing underprediction of prices.

---

## 🏗️ Repository Structure

```
SmartProductPricing/
│
├── src/
│   ├── train_nn_enhanced.py      # Neural network training script
│   ├── sample_code.py            # Final inference/prediction script
│   ├── feature_extraction.py     # CLIP embedding generation
│   ├── config.py                 # File paths, constants, and seeds
│
├── models/
│   ├── best_nn_enhanced.pth      # Trained PyTorch model
│
├── dataset/
│   ├── train_images/             # Product images
│   ├── train_metadata.csv        # Product titles, descriptions, prices
│
└── README.md
```

---

## 🧩 Example Usage

```bash
# 1. Train the model
python src/train_nn_enhanced.py

# 2. Generate predictions
python src/sample_code.py
```

---

## 📘 Learnings & Impact

* Gained hands-on experience in **multi-modal ML**, **neural network optimization**, and **data preprocessing**.
* Strengthened analytical thinking by connecting data signals (visual + textual) to tangible business outcomes (pricing).
* Demonstrated how ML-based automation can enhance **pricing strategy, competitiveness, and profitability** in e-commerce.

---

## 🧑‍💻 Author

**Bishal Das**
📧 [dasbishal1717@gmail.com](mailto:dasbishal1717@gmail.com)
🔗 [GitHub](https://github.com/Bishal-NITS-2003) | [LinkedIn](https://linkedin.com/in/bishalnits27)
