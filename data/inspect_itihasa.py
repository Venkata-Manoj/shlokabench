from datasets import load_dataset
from huggingface_hub import HfApi
import json

api = HfApi()
print("Repo files:", api.list_repo_files("rahular/itihasa", repo_type="dataset"))

ds = load_dataset("rahular/itihasa", revision="refs/convert/parquet")
print("\nDatasetDict structure:")
print(ds)

for split_name, split_ds in ds.items():
    print(f"\n--- Split: {split_name} (rows: {len(split_ds)}) ---")
    print("Columns:", split_ds.column_names)
    print("Features:", split_ds.features)
    for i in range(3):
        print(f"Row {i}:", json.dumps(split_ds[i], ensure_ascii=False))
    print(f"Last Row ({len(split_ds)-1}):", json.dumps(split_ds[-1], ensure_ascii=False))
