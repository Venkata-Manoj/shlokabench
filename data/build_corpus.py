import json
import random
import re

random.seed(42)

def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()

def normalize_ch_str(raw_ch: str) -> str:
    # Fix OCR 'O' -> '0' in chapter numbers (e.g., '1O' -> '10', '1OO' -> '100')
    s = str(raw_ch or "").strip()
    if re.fullmatch(r"[0-9O]+", s):
        s = s.replace("O", "0")
    return s

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

records = []
seen_ids = set()
skipped_duplicates = []

# 1. Process Valmiki Ramayana (7 Kandas across vol-i .. vol-iv)
ram_kanda_map = [
    ("vol-i", 0, 77, 1, "Bala Kanda"),
    ("vol-i", 77, 196, 2, "Ayodhya Kanda"),
    ("vol-ii", 0, 73, 3, "Aranya Kanda"),
    ("vol-ii", 73, 140, 4, "Kishkindha Kanda"),
    ("vol-ii", 140, 207, 5, "Sundara Kanda"),
    ("vol-iii", 0, 128, 6, "Yuddha Kanda"),
    ("vol-iv", 0, 111, 7, "Uttara Kanda"),
]

for vol, start, end, kanda_num, kanda_name in ram_kanda_map:
    seen_ch = {}
    for idx in range(start, end):
        ch_obj = ram[vol][idx]
        # Skip exact duplicate chapter vol-iii[123] (identical to vol-iii[122])
        if idx > start and ch_obj["sn"] == ram[vol][idx - 1]["sn"] and ch_obj["en"] == ram[vol][idx - 1]["en"]:
            skipped_duplicates.append(f"RAM {vol}[{idx}] ch={ch_obj['chapter']} ({len(ch_obj['sn'])} verses)")
            continue

        ch_clean = normalize_ch_str(ch_obj["chapter"])
        ch_int = int(ch_clean)
        seen_ch[ch_int] = seen_ch.get(ch_int, 0) + 1
        ch_tag = f"{ch_int:03d}" if seen_ch[ch_int] == 1 else f"{ch_int:03d}_{seen_ch[ch_int]}"

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            verse_id = f"RAM.{kanda_num:02d}.{ch_tag}.{v_idx:03d}"
            assert verse_id not in seen_ids, f"Duplicate ID: {verse_id}"
            seen_ids.add(verse_id)
            records.append({
                "verse_id": verse_id,
                "text": "RAM",
                "book": kanda_name,
                "sub_book": None,
                "chapter": ch_int,
                "verse": v_idx,
                "sn": clean_text(sn),
                "en": clean_text(en),
                "alt_id": None,
            })

# 2. Process Mahabharata (18 Parvas) + Bhagavad Gita (Bhishma Parva ch 25-42 -> BG 01-18)
mbh_parva_map = [
    ("vol-i", 0, 234, 1, "Adi Parva"),
    ("vol-i", 234, 315, 2, "Sabha Parva"),
    ("vol-ii", 0, 315, 3, "Vana Parva"),
    ("vol-iii", 0, 72, 4, "Virata Parva"),
    ("vol-iii", 72, 266, 5, "Udyoga Parva"),
    ("vol-iv", 0, 124, 6, "Bhishma Parva"),
    ("vol-v", 0, 203, 7, "Drona Parva"),
    ("vol-vi", 0, 96, 8, "Karna Parva"),
    ("vol-vi", 96, 161, 9, "Shalya Parva"),
    ("vol-vi", 161, 179, 10, "Sauptika Parva"),
    ("vol-vi", 179, 206, 11, "Stri Parva"),
    ("vol-vii", 0, 173, 12, "Shanti Parva"),
    ("vol-viii", 0, 192, 12, "Shanti Parva"),
    ("vol-ix", 0, 168, 13, "Anushasana Parva"),
    ("vol-ix", 168, 260, 14, "Ashvamedhika Parva"),
    ("vol-ix", 260, 299, 15, "Ashramavasika Parva"),
    ("vol-ix", 299, 307, 16, "Mausala Parva"),
    ("vol-ix", 307, 310, 17, "Mahaprasthanika Parva"),
    ("vol-ix", 310, 316, 18, "Svargarohanika Parva"),
]

seen_ch_by_parva = {}
for vol, start, end, parva_num, parva_name in mbh_parva_map:
    seen_ch = seen_ch_by_parva.setdefault(parva_num, {})
    for idx in range(start, end):
        ch_obj = mbh[vol][idx]
        ch_clean = normalize_ch_str(ch_obj["chapter"])
        ch_int = int(ch_clean)
        seen_ch[ch_int] = seen_ch.get(ch_int, 0) + 1
        ch_tag = f"{ch_int:03d}" if seen_ch[ch_int] == 1 else f"{ch_int:03d}_{seen_ch[ch_int]}"

        is_bg = (vol == "vol-iv" and 25 <= idx <= 42)
        bg_ch = (idx - 25 + 1) if is_bg else None

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            mbh_id = f"MBH.{parva_num:02d}.{ch_tag}.{v_idx:03d}"
            if is_bg:
                verse_id = f"BG.{bg_ch:02d}.{v_idx:02d}"
                text_code = "BG"
                book_name = "Bhagavad Gita"
                alt_id = mbh_id
                chap_num = bg_ch
            else:
                verse_id = mbh_id
                text_code = "MBH"
                book_name = parva_name
                alt_id = None
                chap_num = ch_int

            assert verse_id not in seen_ids, f"Duplicate ID: {verse_id}"
            seen_ids.add(verse_id)
            records.append({
                "verse_id": verse_id,
                "text": text_code,
                "book": book_name,
                "sub_book": clean_text(ch_obj.get("parva") or ""),
                "chapter": chap_num,
                "verse": v_idx,
                "sn": clean_text(sn),
                "en": clean_text(en),
                "alt_id": alt_id,
            })

out_path = "data/processed/corpus.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

counts = {}
for r in records:
    counts[r["text"]] = counts.get(r["text"], 0) + 1

print("=== CORPUS BUILD SUMMARY ===")
print(f"Total unique records written: {len(records)}")
print(f"Counts by text: {counts}")
print(f"Skipped exact duplicates: {skipped_duplicates}")
print(f"Schema keys: {list(records[0].keys())}")

print("\n=== 20 RANDOM VERSES (seed=42) ===")
for sample in random.sample(records, 20):
    print(json.dumps(sample, ensure_ascii=False))