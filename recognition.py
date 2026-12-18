import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Load dataset
df = pd.read_csv("dataset.csv")

# Separate features and labels
X = df.drop(columns=['ταυτότητα']).astype(float)
y = LabelEncoder().fit_transform(df['ταυτότητα'])
y_cat = to_categorical(y)

# Train/test split (before scaling to prevent test set leakage)
x_train, x_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.25, stratify=y, random_state=42
)

# Feature normalization (fit only on training data)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Build the neural network
model = Sequential([
    Dense(256, activation='relu', input_shape=(x_train.shape[1],)),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(3, activation='softmax')  # 3 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Model training
model.fit(x_train, y_train, epochs=100, batch_size=16, validation_split=0.2, verbose=1)

# Prediction and evaluation
y_pred_probs = model.predict(x_test)
y_pred = y_pred_probs.argmax(axis=1)
y_true = y_test.argmax(axis=1)

print("Accuracy:", accuracy_score(y_true, y_pred))
print(classification_report(y_true, y_pred))
