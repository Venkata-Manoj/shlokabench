from datasets import load_dataset
import re

ds = load_dataset("rahular/itihasa", revision="refs/convert/parquet")

empty_en, empty_sn, empty_both = 0, 0, 0
colophons = []
gita_hits = []

for split_name, split_ds in ds.items():
    for idx, row in enumerate(split_ds):
        en = (row["translation"]["en"] or "").strip()
        sn = (row["translation"]["sn"] or "").strip()
        if not en and not sn:
            empty_both += 1
            continue
        if not en:
            empty_en += 1
        if not sn:
            empty_sn += 1

        if "इति श्री" in sn or "सर्गः" in sn or "अध्यायः" in sn:
            if len(colophons) < 10:
                colophons.append((split_name, idx, sn[:120], en[:120]))

        if "धर्मक्षेत्रे कुरुक्षेत्रे" in sn or "कर्मण्येवाधिकारस्ते" in sn:
            gita_hits.append((split_name, idx, sn[:100], en[:100]))

print(f"Total rows: {sum(len(s) for s in ds.values())}")
print(f"Empty both: {empty_both} | Empty en only: {empty_en} | Empty sn only: {empty_sn}")
print(f"\nColophon matches (showing up to 10): {len(colophons)}")
for c in colophons:
    print(" ", c)

print(f"\nBhagavad Gita anchor hits: {len(gita_hits)}")
for g in gita_hits:
    print(" ", g)