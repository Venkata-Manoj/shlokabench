from datasets import load_dataset
import re

ds = load_dataset("rahular/itihasa", revision="refs/convert/parquet")

for split_name, split_ds in ds.items():
    iti_count = 0
    thus_ends_count = 0
    ram_colophons = 0
    mbh_colophons = 0
    sample_colophons = []

    for idx, row in enumerate(split_ds):
        en = (row["translation"]["en"] or "").strip()
        sn = (row["translation"]["sn"] or "").strip()
        if not en and not sn:
            continue

        has_iti = bool(re.search(r"इति\s*श्री", sn))
        has_thus = bool(re.search(r"Thus\s+ends", en, re.IGNORECASE))

        if has_iti:
            iti_count += 1
        if has_thus:
            thus_ends_count += 1
        if "इति श्रीरामायणे" in sn or "इति श्रीमद्रामायणे" in sn or "Ramayana" in en:
            if has_iti or has_thus:
                ram_colophons += 1
        if "इति श्रीमहाभारते" in sn or "Parva" in en:
            if has_iti or has_thus:
                mbh_colophons += 1

        if (has_iti or has_thus) and len(sample_colophons) < 5:
            sample_colophons.append((idx, sn[-110:], en[-110:]))

    print(f"=== Split: {split_name} (non-empty: {len(split_ds)-1}) ===")
    print(f"  'इति श्री' matches: {iti_count} | 'Thus ends' matches: {thus_ends_count}")
    print(f"  Ramayana colophons: {ram_colophons} | Mahabharata colophons: {mbh_colophons}")
    for idx, s, e in sample_colophons:
        print(f"  [{idx}] SN: {s} || EN: {e}")