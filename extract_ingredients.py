import pandas as pd
from collections import Counter
import re

file_path = "en.openfoodfacts.org.products.csv"

ingredient_counter = Counter()

chunk_size = 50000  # process 50k rows at a time

print("Starting processing...")

for chunk in pd.read_csv(
    file_path,
    sep="\t",                 # IMPORTANT (tab separated)
    usecols=["ingredients_text"],
    chunksize=chunk_size,
    low_memory=False
):
    chunk = chunk.dropna()

    for text in chunk["ingredients_text"]:
        parts = re.split(r',|;|\(|\)', str(text).lower())
        for p in parts:
            item = p.strip()
            if len(item) > 2:
                ingredient_counter[item] += 1

    print("Processed another 50k rows...")

print("Finished processing file.")

# Get top 5000 ngredients
top_5000= ingredient_counter.most_common(5000)

df_top = pd.DataFrame(top_5000,columns=["ingredient", "frequency"])

df_top.to_csv("top_5000ingredients.csv", index=False)

print("Top 5000 ingredients")