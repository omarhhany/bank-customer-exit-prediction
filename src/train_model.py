import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("data/bank_customers.csv")

# Drop unnecessary columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

# Convert categorical variables
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

# Separate features and target
X = df.drop("Exited", axis=1)
y = df["Exited"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/customer_exit_model.pkl")

# Save scaler
joblib.dump(scaler, "models/scaler.pkl")

print("Model and scaler saved successfully!")