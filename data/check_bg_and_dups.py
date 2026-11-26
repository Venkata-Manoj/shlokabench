import json
import re

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

# 1. Compare MBH vol-iv[15] (12 verses) vs [16] (18 verses)
v15, v16 = mbh["vol-iv"][15], mbh["vol-iv"][16]
print("=== MBH vol-iv[15] vs [16] ===")
for i in range(12):
    if v15["en"][i] != v16["en"][i] or v15["sn"][i] != v16["sn"][i]:
        print(f"  Diff at verse {i}:")
        print("   15:", v15["en"][i][:80])
        print("   16:", v16["en"][i][:80])

# 2. Check all 18 Bhagavad Gita chapters (vol-iv[25..42])
print("\n=== BHAGAVAD GITA 18 CHAPTERS ===")
bg_total = 0
for bg_ch, idx in enumerate(range(25, 43), 1):
    c = mbh["vol-iv"][idx]
    n = len(c["sn"])
    bg_total += n
    print(f"  BG.{bg_ch:02d} (Bhishma ch={c['chapter']}): {n} verses | first: {c['en'][0][:60]}")
print(f"Total BG verses: {bg_total}")

# 3. Check control characters (\n, \r, \t) across raw JSONs
ctrl_en, ctrl_sn = 0, 0
for data in (ram, mbh):
    for chapters in data.values():
        for c in chapters:
            for s, e in zip(c["sn"], c["en"]):
                if re.search(r"[\n\r\t]", e): ctrl_en += 1
                if re.search(r"[\n\r\t]", s): ctrl_sn += 1
print(f"\nControl chars (\\n/\\r/\\t) -> EN: {ctrl_en}, SN: {ctrl_sn}")
