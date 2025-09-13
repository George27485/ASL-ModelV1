#to install libraries, use pip install followed by name
#this is in 3.10 so use pip3 to install libraries. pip for v 3.12
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ✅ Use tf.keras only (no standalone 'keras' import)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import numpy as np
import joblib
import cv2

# ----- (optional) try to import MediaPipe for webcam demo -----
try:
    import mediapipe as mp          # on Apple Silicon, install via: pip install mediapipe-silicon
    HAS_MEDIAPIPE = True
except Exception:
    HAS_MEDIAPIPE = False

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

file_path = "/Users/georgealvarez/Desktop/asl_landmarks_final.csv"

df = pd.read_csv(file_path)

# TO EXPLORE THE DATA
#rint(df.head(5))       #shows the first 5 rows
#print(df.shape)        # sees how many rows and columns
#print(df.columns)      # column names
#print(df.head())       # first few rows
#print(df["label"].value_counts())  # distribution of classes

#This sanity check
#print("Rows, Cols:", df.shape)
#print(df.dtypes.head())
#print("Total missing values:", df.isna().sum().sum())

# Features = all columns except 'label', for example it would be coordinates: x0, y0, z0, x1, y1, z1 …)., so the 'coordinates' will be excluded.
#X = df.drop(columns=['label']).values   #drops the label column
# Labels = just the 'label' column
#y = df['label'].values   #Takes just the label column so it ends uo being 'ABCD..." LATER on

# numbers are labeled as text in the file, this will force it to be numeric.
X_df = df.drop(columns=['label']).apply(pd.to_numeric, errors='coerce')
# fill any NaNs after coercion (median per column)
X_df = X_df.fillna(X_df.median(numeric_only=True))
X = X_df.to_numpy(dtype=np.float32)
y = df['label'].astype(str).values

# Split the dataset into training and testing sets
#this unpacks the results into 4 parts. two for train set two for test.
#x and y are taken form the split earlier
#test size means 20% go in the test set and the other 80% go into the train set.
#random state means itll be the same test and train every time. otherwise it would be random. 42 IS A SEED NUMBER
#stratify is for keeping the things balanced so that there isnt 50% A's and 0 z's
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training set shape:", X_train.shape, y_train.shape)
print("Testing set shape:", X_test.shape, y_test.shape)

# Build a pipeline: scale features → logistic regression
#pipeline function lets you chain steps.
baseline = Pipeline([
    ('scaler', StandardScaler()),   # scales coordinates for stability. model might think some numbers are more important because theyre larger which isnt the case.
    ('clf', LogisticRegression(max_iter=1000))   # basic classifier, predicts which category it belongs to.  “This looks 70% like an A, 20% like a B, 10% like a C → so I’ll call it A.”
])

# Train on the training set
# the .fit is telling it to learn from this data.
baseline.fit(X_train, y_train)

# Predict on the test set
#.predict() means “use the trained model to guess answers.”
#X_test → the 20% of data the model has never seen before.
#y_pred → the model’s guesses for those rows (a list of letters like "A", "B", "C").
y_pred = baseline.predict(X_test)

# Evaluate performance
print("Baseline Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report (Baseline):\n", classification_report(y_test, y_pred))

# ----- Neural Network (MLP) -----

# Encode labels before training NN
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc  = le.transform(y_test)

num_classes = len(le.classes_)
print("Classes:", list(le.classes_), "→", num_classes)

# Scale inputs . so model doesnt assume the higher numbers are more important
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# Define Neural network
model = keras.Sequential([
    layers.Input(shape=(X_train_s.shape[1],)),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

# Compile
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss='sparse_categorical_crossentropy',   # ✅ works with integer labels
    metrics=['accuracy']
)

# Train
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=10,
    restore_best_weights=True
)
reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_accuracy', factor=0.5, patience=5, min_lr=1e-5
)

history = model.fit(
    X_train_s, y_train_enc,
    validation_split=0.2,
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Evaluate on unseen test set
test_loss, test_acc = model.evaluate(X_test_s, y_test_enc, verbose=0)
print(f"Neural net test accuracy: {test_acc:.4f}")

#to save artifacts to train model later
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(le, 'label_encoder.joblib')
model.save('asl_landmarks_mlp.keras')
print("Saved: scaler.joblib, label_encoder.joblib, asl_landmarks_mlp.keras")

# ===== Helpers for webcam demo =====
def _coords_mode_from_scaler(_scaler):
    expected_features = _scaler.n_features_in_
    # 21 landmarks → 42 features if x,y ; 63 if x,y,z
    if expected_features % 21 != 0:
        return 2  # assume x,y only if weird
    return expected_features // 21

def open_camera():
    """More reliable camera opener for macOS."""
    candidates = [(0, None), (0, cv2.CAP_AVFOUNDATION), (1, None), (2, None)]
    for idx, backend in candidates:
        cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)
        if cap.isOpened():
            return cap
    raise RuntimeError("Could not open camera. Check macOS Settings → Privacy & Security → Camera and allow PyCharm/Python.")

# ===== Inference / Live Demo (uses MediaPipe if available) =====
if HAS_MEDIAPIPE:
    # Load saved artifacts
    scaler = joblib.load('scaler.joblib')
    le = joblib.load('label_encoder.joblib')
    model = tf.keras.models.load_model('asl_landmarks_mlp.keras')

    coords_per_lm = _coords_mode_from_scaler(scaler)
    USE_Z = (coords_per_lm == 3)

    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils

    def extract_features(hand_landmarks, use_z=False):
        coords = []
        for lm in hand_landmarks.landmark:
            coords.append(lm.x)
            coords.append(lm.y)
            if use_z:
                coords.append(lm.z)
        Xf = np.array(coords, dtype=np.float32).reshape(1, -1)
        Xf = scaler.transform(Xf)   # same scaler used at train time
        return Xf

    cap = open_camera()
    with mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6) as hands:
        print("ASL Live Demo — press 'q' to quit")
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)  # mirror view
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            if results.multi_hand_landmarks:
                for hand in results.multi_hand_landmarks:
                    # Draw landmarks
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                    # Predict
                    X_feat = extract_features(hand, use_z=USE_Z)
                    proba = model.predict(X_feat, verbose=0)[0]
                    pred_idx = int(np.argmax(proba))
                    letter = le.inverse_transform([pred_idx])[0]
                    conf = float(proba[pred_idx])

                    cv2.putText(frame, f"{letter} ({conf:.2f})",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 0), 2)

            cv2.imshow("ASL Live Demo (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
else:
    print("\n[Notice] MediaPipe not available; skipping webcam demo.")
    print("If you want live landmarks on Apple Silicon, install:")
    print("    pip install mediapipe-silicon")
