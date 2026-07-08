import pandas as pd

input_file = "jio_corpus.jsonl"
output_file = "jio_corpus.csv"

print("Reading JSONL...")

df = pd.read_json(input_file, lines=True)

print(f"Loaded {len(df)} rows.")

print("Writing CSV...")

df.to_csv(output_file, index=False)

print("Done!")