import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from tensorflow import keras
from tensorflow.keras import layers
import keras_tuner as kt

# =========================
# Function to train + evaluate models
# =========================
def train_models(csv_path):
    print(f"\n==============================")
    print(f"📁 Using dataset: {csv_path}")
    print(f"==============================")

    df = pd.read_csv(csv_path)

    # Drop unnecessary columns
    X = df.drop(['filename', 'label'], axis=1)
    y = df['label']

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    results = {}

    # ---------------------
    # Random Forest
    # ---------------------
    print("\n🔹 Training Random Forest...")
    rf = RandomForestClassifier(random_state=42)
    param_grid_rf = {
        'n_estimators': [100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5],
    }
    grid_rf = GridSearchCV(rf, param_grid_rf, cv=3, n_jobs=-1, verbose=0)
    grid_rf.fit(X_train, y_train)
    best_rf = grid_rf.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    results["Random Forest"] = accuracy_score(y_test, y_pred_rf)
    print("Best Params RF:", grid_rf.best_params_)
    print("Random Forest Accuracy:", results["Random Forest"])

    # ---------------------
    # XGBoost
    # ---------------------
    print("\n🔹 Training XGBoost...")
    xgb = XGBClassifier(eval_metric='mlogloss', use_label_encoder=False)
    param_grid_xgb = {
        'n_estimators': [100, 200],
        'max_depth': [4, 6],
        'learning_rate': [0.05, 0.1],
    }
    grid_xgb = GridSearchCV(xgb, param_grid_xgb, cv=3, n_jobs=-1, verbose=0)
    grid_xgb.fit(X_train, y_train)
    best_xgb = grid_xgb.best_estimator_
    y_pred_xgb = best_xgb.predict(X_test)
    results["XGBoost"] = accuracy_score(y_test, y_pred_xgb)
    print("Best Params XGB:", grid_xgb.best_params_)
    print("XGBoost Accuracy:", results["XGBoost"])

    # ---------------------
    # Neural Network (MLP)
    # ---------------------
    print("\n🔹 Training Neural Network (MLP)...")

    def build_model(hp):
        model = keras.Sequential()
        model.add(layers.Input(shape=(X_train.shape[1],)))
        for i in range(hp.Int('layers', 1, 3)):
            model.add(layers.Dense(
                units=hp.Int(f'units_{i}', min_value=64, max_value=512, step=64),
                activation='relu'
            ))
            model.add(layers.Dropout(hp.Float(f'dropout_{i}', 0.1, 0.5, step=0.1)))
        model.add(layers.Dense(len(np.unique(y)), activation='softmax'))
        model.compile(
            optimizer=keras.optimizers.Adam(
                hp.Choice('learning_rate', [1e-2, 1e-3, 1e-4])
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    tuner = kt.RandomSearch(
        build_model,
        objective='val_accuracy',
        max_trials=3,
        overwrite=True,
        directory='tuner_dir',
        project_name=f'gtzan_{csv_path}'
    )

    tuner.search(X_train, y_train, epochs=10, validation_split=0.2, verbose=0)
    best_nn = tuner.get_best_models(num_models=1)[0]
    nn_eval = best_nn.evaluate(X_test, y_test, verbose=0)
    results["Neural Network"] = nn_eval[1]
    print("Neural Network Accuracy:", results["Neural Network"])

    print("\n✅ Model Comparison for", csv_path)
    for model, acc in results.items():
        print(f"{model}: {acc:.4f}")

    return results


# =========================
# Run on both CSVs
# =========================
results_30 = train_models("features_30_sec.csv")
results_3 = train_models("features_3_sec.csv")

# =========================
# Compare across datasets
# =========================
print("\n==============================")
print("📊 FINAL COMPARISON")
print("==============================")
print("\n--- 30-sec features ---")
for model, acc in results_30.items():
    print(f"{model}: {acc:.4f}")

print("\n--- 3-sec features ---")
for model, acc in results_3.items():
    print(f"{model}: {acc:.4f}")
