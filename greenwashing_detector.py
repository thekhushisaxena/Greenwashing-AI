import re
from product_risk import analyze_product

GREEN_TERMS = [
    "eco-friendly",
    "natural",
    "green",
    "sustainable",
    "healthy",
    "clean"
]

def extract_claims(text):
    sentences = re.split(r"[.!?]", text.lower())
    claims = []

    for s in sentences:
        for word in GREEN_TERMS:
            if word in s:
                claims.append(s.strip())
                break

    return claims


def detect_greenwashing(product_name, marketing_text, ingredients):

    claims = extract_claims(marketing_text)

    print("\nDetected Claims:")
    for c in claims:
        print("-", c)

    print("\nRunning Ingredient Risk Analysis...\n")

    analyze_product(product_name, ingredients)

    if len(claims) > 0:
        print("\n⚠ Potential Greenwashing Risk Detected")

detect_greenwashing(
    "Chocolate Spread",
    "Our eco-friendly healthy spread is made with natural ingredients",
    "sugar (45%), palm oil (30%), cocoa (15%), milk powder (10%)"
)