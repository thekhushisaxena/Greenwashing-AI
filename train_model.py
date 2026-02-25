import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
import pickle

print("Loading dataset...")

df = pd.read_csv("labeled_ingredients.csv")

# Clean data
df = df.dropna(subset=["ingredient", "harm_level"])
df["ingredient"] = df["ingredient"].astype(str)

print("Label distribution:")
print(df["harm_level"].value_counts())

print("Encoding 4-class labels...")

# 🔥 NO BINARY CONVERSION
le = LabelEncoder()
df["label"] = le.fit_transform(df["harm_level"])

print("Classes:", le.classes_)

print("Vectorizing text...")

vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(df["ingredient"])
y = df["label"]

print("Splitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # important for multi-class
)

print("Training model...")

model = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

print("Evaluating model...")

y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

print("Saving model files...")

pickle.dump(model, open("harm_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("✅ 4-class model trained and saved successfully!")