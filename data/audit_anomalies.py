import json
import re

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

# 1. Check chapter number anomalies in Ramayana
ram_kanda_map = [
    ("vol-i", 0, 77, 1),
    ("vol-i", 77, 196, 2),
    ("vol-ii", 0, 73, 3),
    ("vol-ii", 73, 140, 4),
    ("vol-ii", 140, 207, 5),
    ("vol-iii", 0, 128, 6),
    ("vol-iv", 0, 111, 7),
]

print("=== RAMAYANA CHAPTER ANOMALIES ===")
for vol, start, end, kanda in ram_kanda_map:
    seen = set()
    for idx in range(start, end):
        ch = str(ram[vol][idx]["chapter"]).strip()
        if not ch.isdigit() or int(ch) in seen:
            print(f"  Kanda {kanda} ({vol}[{idx}]): ch={ch!r} (seen={int(ch) in seen if ch.isdigit() else 'non-digit'})")
        if ch.isdigit():
            seen.add(int(ch))

# 2. Check chapter number anomalies in Mahabharata
mbh_parva_map = [
    ("vol-i", 0, 234, 1),
    ("vol-i", 234, 315, 2),
    ("vol-ii", 0, 315, 3),
    ("vol-iii", 0, 72, 4),
    ("vol-iii", 72, 266, 5),
    ("vol-iv", 0, 124, 6),
    ("vol-v", 0, 203, 7),
    ("vol-vi", 0, 96, 8),
    ("vol-vi", 96, 161, 9),
    ("vol-vi", 161, 179, 10),
    ("vol-vi", 179, 206, 11),
    ("vol-vii", 0, 173, 12),
    ("vol-viii", 0, 192, 12),  # continues Parva 12 (Shanti)
    ("vol-ix", 0, 168, 13),
    ("vol-ix", 168, 260, 14),
    ("vol-ix", 260, 299, 15),
    ("vol-ix", 299, 307, 16),
    ("vol-ix", 307, 310, 17),
    ("vol-ix", 310, 316, 18),
]

print("\n=== MAHABHARATA CHAPTER ANOMALIES ===")
seen_by_parva = {}
for vol, start, end, parva in mbh_parva_map:
    seen = seen_by_parva.setdefault(parva, set())
    for idx in range(start, end):
        ch = str(mbh[vol][idx]["chapter"]).strip()
        if not ch.isdigit() or int(ch) in seen:
            print(f"  Parva {parva:02d} ({vol}[{idx}]): ch={ch!r} (parva_label={mbh[vol][idx].get('parva')!r})")
        if ch.isdigit():
            seen.add(int(ch))

# 3. Inspect Bhagavad Gita Ch 2 (vol-iv[26]) around verse 47 and sn/en length mismatches
print("\n=== BHAGAVAD GITA CH 2 CHECK ===")
bg2 = mbh["vol-iv"][26]
print(f"len(sn)={len(bg2['sn'])}, len(en)={len(bg2['en'])}")
for i, (s, e) in enumerate(zip(bg2["sn"], bg2["en"]), 1):
    if "कर्मण्येवाधिकारस्ते" in s:
        print(f"  Found at 1-based index {i}: SN={s} || EN={e}")

# 4. Check sn vs en length mismatches across entire corpus
mismatches = 0
for name, data in [("RAM", ram), ("MBH", mbh)]:
    for vol, chapters in data.items():
        for i, c in enumerate(chapters):
            if len(c.get("sn", [])) != len(c.get("en", [])):
                mismatches += 1
                print(f"  Length mismatch in {name} {vol}[{i}]: sn={len(c['sn'])}, en={len(c['en'])}")
print(f"\nTotal sn/en array length mismatches: {mismatches}")