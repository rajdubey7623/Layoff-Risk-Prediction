import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("../data/company_data.csv")

# Encode categorical columns
le_dict = {}
categorical_cols = ["hiring_trend","industry","profit_status","market_condition","layoff_risk"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Split features and target
X = df.drop("layoff_risk", axis=1)
y = df["layoff_risk"]

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# Save model
pickle.dump(model, open("layoff_model.pkl", "wb"))
pickle.dump(le_dict, open("encoders.pkl", "wb"))

print("Model trained and saved successfully!")