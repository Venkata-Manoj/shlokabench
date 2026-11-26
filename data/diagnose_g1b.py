import json
import re
import urllib.request
import urllib.parse
from collections import defaultdict

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

def extract_printed_verse(sn: str):
    # Match trailing Devanagari/ASCII digits after dandas or at end of string
    m = re.search(r"[।॥\s]*([०-९0-9]+)[।॥\s]*$", sn.strip())
    if not m:
        return None
    val = int(m.group(1).translate(DEV_DIGITS))
    return val if val > 0 else None

def is_multi_verse(sn: str) -> bool:
    # Strip trailing dandas + optional verse number
    core = re.sub(r"[।॥\s०-९0-9]+$", "", sn.strip())
    # If double-danda ॥ still appears inside the body, row spans/splits across verses
    return "॥" in core

def norm_sn(sn: str) -> str:
    # Strip dandas, numerals, punctuation, and all whitespace
    s = re.sub(r"[।॥०-९0-9\s\.,;:'\"\-–—\(\)\[\]\?]+", "", sn)
    return s

total = 0
has_num = 0
mismatch_num = 0
multi_count = 0
norm_map = defaultdict(list)

for work, data in [("RAM", ram), ("MBH", mbh)]:
    for vol, chapters in data.items():
        for c_idx, ch in enumerate(chapters):
            for v_idx, (sn, en) in enumerate(zip(ch["sn"], ch["en"]), 1):
                total += 1
                pv = extract_printed_verse(sn)
                if pv is not None:
                    has_num += 1
                    if pv != v_idx:
                        mismatch_num += 1
                if is_multi_verse(sn):
                    multi_count += 1
                ns = norm_sn(sn)
                if ns:
                    norm_map[ns].append((work, vol, c_idx, ch["chapter"], v_idx, sn[:70]))

near_dups = {k: v for k, v in norm_map.items() if len(v) > 1}
dup_rows = sum(len(v) for v in near_dups.values())

print("=== 1. PRINTED NUMERALS & MULTI-VERSE STATS (ALL 93,030 RAW ROWS) ===")
print(f"Total raw rows: {total}")
print(f"Rows with trailing printed numeral: {has_num} ({has_num/total*100:.2f}%)")
print(f"Printed numeral != row index: {mismatch_num} / {has_num} ({mismatch_num/max(has_num,1)*100:.2f}% of numbered, {mismatch_num/total*100:.2f}% of all)")
print(f"Rows flagged multi_verse (॥ inside body): {multi_count} ({multi_count/total*100:.2f}%)")

print("\n=== 2. NEAR-DUPLICATES (NORMALIZED SANSKRIT) ===")
print(f"Unique normalized strings appearing >1 time: {len(near_dups)} (involving {dup_rows} rows)")
for k, v in list(near_dups.items())[:10]:
    print(f"  count={len(v)} -> {v[0][:5]} & {v[1][:5]} | {v[0][5]}")

# 3. Check DCS Mahābhārata files for Bhīṣmaparvan (Bhagavadgītā)
print("\n=== 3. DCS MAHABHARATA BHISHMAPARVAN FILES ===")
enc = urllib.parse.quote("Mahābhārata")
url = f"https://api.github.com/repos/OliverHellwig/sanskrit/contents/dcs/data/conllu/files/{enc}"
req = urllib.request.Request(url, headers={"User-Agent": "ShlokaBench"})
with urllib.request.urlopen(req, timeout=20) as resp:
    files = json.loads(resp.read().decode("utf-8"))

# Bhishmaparvan is Parva 6 in DCS (MBh, 6, 23 to MBh, 6, 40 is Bhagavad Gita in Critical Edition)
bhishma_gita = [f["name"] for f in files if "MBh, 6," in f["name"] and any(f"MBh, 6, {ch}-" in f["name"] for ch in range(20, 45))]
print(f"Matching DCS Bhishma 20-44 files ({len(bhishma_gita)}):")
for name in bhishma_gita:
    print(" ", name)
