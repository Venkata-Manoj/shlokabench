import json
import re

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

# 1. Compare duplicate chapters
print("=== 1. RAM vol-iii[122] vs [123] ===")
c122, c123 = ram["vol-iii"][122], ram["vol-iii"][123]
print("Exact sn match:", c122["sn"] == c123["sn"])
print("Exact en match:", c122["en"] == c123["en"])

print("\n=== 2. MBH vol-iii[245] vs [246] ===")
m245, m246 = mbh["vol-iii"][245], mbh["vol-iii"][246]
print("245 last en:", m245["en"][-1][:90])
print("246 first en:", m246["en"][0][:90])
print("Overlap count:", len(set(m245["sn"]) & set(m246["sn"])))

print("\n=== 3. MBH vol-iv[15] vs [16] ===")
v15, v16 = mbh["vol-iv"][15], mbh["vol-iv"][16]
print("15 first 3 en:", [x[:60] for x in v15["en"][:3]])
print("16 first 3 en:", [x[:60] for x in v16["en"][:3]])
print("Exact prefix match (all 12 verses of 15 in 16):", v15["sn"] == v16["sn"][:len(v15["sn"])])

# 4. Scan OCR noise patterns across all 93,030 verses
multi_space_en = 0
multi_space_sn = 0
empty_verses = 0
sample_spaces = []

for name, data in [("RAM", ram), ("MBH", mbh)]:
    for vol, chapters in data.items():
        for c in chapters:
            for s, e in zip(c["sn"], c["en"]):
                if not s.strip() or not e.strip():
                    empty_verses += 1
                if re.search(r"  +", e):
                    multi_space_en += 1
                    if len(sample_spaces) < 6:
                        sample_spaces.append(("EN", e[:100]))
                if re.search(r"  +", s):
                    multi_space_sn += 1
                    if len(sample_spaces) < 12:
                        sample_spaces.append(("SN", s[:100]))

print(f"\n=== 4. OCR NOISE SUMMARY ===")
print(f"Empty verse strings: {empty_verses}")
print(f"Verses with 2+ consecutive spaces in EN: {multi_space_en}")
print(f"Verses with 2+ consecutive spaces in SN: {multi_space_sn}")
for lang, txt in sample_spaces:
    print(f"  [{lang}] {txt!r}")
