import pickle
import re

model = pickle.load(open("harm_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

SEVERITY_SCORE = {
    "safe": 1,
    "moderate": 2,
    "moderately high": 4,
    "hazardous": 7
}

def override_label(ingredient):

    ingredient = ingredient.lower()

    if "high fructose corn syrup" in ingredient:
        return "moderately high"
    if "sugar" in ingredient:
        return "moderately high"
    if "hydrogenated" in ingredient:
        return "hazardous"
    if "nitrite" in ingredient or "nitrate" in ingredient:
        return "hazardous"

    return None


def extract_percentage(ingredient):
    match = re.search(r"\((\d+\.?\d*)%\)", ingredient)
    if match:
        return float(match.group(1))
    return None


def is_unknown_ingredient(ingredient):

    tokens = ingredient.split()
    known_tokens = 0

    for t in tokens:
        if t in vectorizer.vocabulary_:
            known_tokens += 1

    if len(tokens) == 0:
        return True

    return (known_tokens / len(tokens)) < 0.3


def analyze_product(product_name, ingredient_text):

    print("\n========================================")
    print("Product:", product_name)
    print("========================================")

    raw_ingredients = [i.strip() for i in ingredient_text.split(",")]

    total_score = 0
    total_weight = 0
    high_risk_count = 0

    for idx, raw_ing in enumerate(raw_ingredients):

        percent = extract_percentage(raw_ing)
        ingredient = re.sub(r"\(\d+\.?\d*%\)", "", raw_ing).strip().lower()

        if percent is not None:
            weight = percent / 100
        else:
            weight = 1 / (idx + 1)

        forced = override_label(ingredient)

        # ⭐ FIXED LOGIC
        if forced:
            label = forced

        elif is_unknown_ingredient(ingredient):
            label = "moderate"
            print(f"{ingredient} → ⚠ UNKNOWN INGREDIENT (fallback: moderate)")

        else:
            X = vectorizer.transform([ingredient])
            pred = model.predict(X)[0]
            label = le.inverse_transform([pred])[0]

        severity = SEVERITY_SCORE.get(label, 2)

        if label in ["moderately high", "hazardous"]:
            high_risk_count += 1

        total_score += severity * weight
        total_weight += weight

        if percent is not None:
            print(f"{ingredient} ({percent}%) → {label}")
        else:
            print(f"{ingredient} → {label} (weight {weight:.2f})")

    avg_score = total_score / total_weight

    if high_risk_count >= 2:
        avg_score += 1.0

    print("\nFinal Risk Score:", round(avg_score, 2))

    if avg_score < 1.4:
        print("🟢 Overall Product: SAFE PRODUCT")
    elif avg_score < 2.3:
        print("🟡 Overall Product: MODERATE RISK")
    elif avg_score < 3.3:
        print("🟠 Overall Product: MODERATELY HIGH RISK")
    else:
        print("🔴 Overall Product: HAZARDOUS PRODUCT")


if __name__ == "__main__":

    analyze_product(
        "Chocolate Spread",
        "sugar (45%), palm oil (30%), cocoa (15%), milk powder (10%)"
    )

    analyze_product(
        "Flavored Yogurt",
        "milk (70%), sugar (15%), strawberry puree, natural flavor"
    )

    analyze_product(
        "Instant Noodles",
        "wheat flour, palm oil, salt, monosodium glutamate, artificial color"
    )

    analyze_product(
        "Test Product",
        "water, sugar, palm oil, titanium dioxide,bioactive complex "
    )