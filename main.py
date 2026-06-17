import pandas as pd
import joblib  # ya joblib agar tumne joblib se save kiya hai
from sklearn.preprocessing import LabelEncoder

# --- Load trained model and scaler ---
with open("autism_model/random_forest_model.pkl", "rb") as f:
    model = joblib.load(f)

with open("autism_model/scaler.pkl", "rb") as f:
    scaler = joblib.load(f)

# --- Load dataset ---
df = pd.read_csv("dataset/autism.csv")

# --- Encode categorical features ---
categorical_cols = ['A1','A2','A3','A4','A5','A6','A7','A8','A9','A10',
                    'Sex','Jauundice','Family_ASD']

le = LabelEncoder()
for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# --- Features ---
feature_cols = ['A1','A2','A3','A4','A5','A6','A7','A8','A9','A10',
                'Age','Sex','Jauundice','Family_ASD']
X = df[feature_cols]

# --- Scale features ---
X_scaled = scaler.transform(X)

# --- Predict ---
df['Prediction'] = model.predict(X_scaled)

# --- Show predictions ---
print(df[['Prediction']])

# --- Save predictions to CSV ---
df.to_csv("autism_predictions.csv", index=False)
print("✅ Predictions saved to autism_predictions.csv")
