import numpy as np
import joblib

# Example: An array with 11 statistical features (replace with your actual feature values)
# Ensure the features are in the same order as during training.
# new_features = np.array([0.5, -1.2, 3.4, 0.7, 2.1, -0.9, 1.3, 0.4, -0.6, 2.8, 1.0])
new_features = np.array([
    -5.04019E-17, 0.0081459, -0.21430411, -0.391884, 0.04031056,
    0.008146, 2.031908845, 1.222443134, 2.483893017, 372.7522812, 0.026675
])

# Reshape to a 2D array since scikit-learn expects shape (n_samples, n_features)
new_features = new_features.reshape(1, -1)

# Load the saved scaler, LDA, and classifier
scaler = joblib.load("scaler.pkl")
lda = joblib.load("lda.pkl")
classifier = joblib.load("classifier.pkl")

# Standardize the new data using the saved scaler
new_features_scaled = scaler.transform(new_features)

# Apply LDA transformation
new_features_lda = lda.transform(new_features_scaled)

# Make the prediction
prediction = classifier.predict(new_features_lda)

print("Predicted label:", prediction[0])
