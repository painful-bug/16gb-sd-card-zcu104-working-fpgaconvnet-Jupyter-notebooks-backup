import joblib
import pandas as pd

# Load saved models
scaler = joblib.load("scaler.pkl")
lda = joblib.load("lda.pkl")
classifier = joblib.load("classifier.pkl")

# Load new data (replace 'New_Data.xlsx' with your file, or construct a DataFrame manually)
new_data = pd.read_excel("New_Data.xlsx")

# Preprocess new data: remove columns not used for inference
X_new = new_data.drop(columns=["Filename", "One Cycle Length", "Turns"])

# Standardize features using the saved scaler
X_new_scaled = scaler.transform(X_new)

# Apply LDA transformation
X_new_lda = lda.transform(X_new_scaled)

# Make predictions
predictions = classifier.predict(X_new_lda)
print("Predictions:", predictions)
