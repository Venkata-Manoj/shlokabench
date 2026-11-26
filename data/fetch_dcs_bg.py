import urllib.request
import urllib.parse
import json
import os
import re

url = "https://api.github.com/repos/OliverHellwig/sanskrit/git/trees/master?recursive=1"
req = urllib.request.Request(url, headers={"User-Agent": "ShlokaBench"})
with urllib.request.urlopen(req, timeout=30) as resp:
    tree = json.loads(resp.read().decode("utf-8"))["tree"]

bg_paths = sorted([
    item["path"] for item in tree
    if any(f"Mahābhārata-0{idx}-" in item["path"] and item["path"].endswith(".conllu") for idx in range(883, 901))
])
print(f"Found {len(bg_paths)} DCS Bhagavad Gita files:")
for p in bg_paths:
    print(" ", p.split("/")[-1])

os.makedirs("data/raw/dcs_bg", exist_ok=True)
dcs_bg = {}

for ch_num, path in enumerate(bg_paths, 1):
    raw_url = "https://raw.githubusercontent.com/OliverHellwig/sanskrit/master/" + urllib.parse.quote(path)
    req = urllib.request.Request(raw_url, headers={"User-Agent": "ShlokaBench"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        content = resp.read().decode("utf-8")
    with open(f"data/raw/dcs_bg/bg_{ch_num:02d}.conllu", "w", encoding="utf-8") as f:
        f.write(content)

    verses = {}
    cur_text = None
    for line in content.splitlines():
        if line.startswith("# text = "):
            cur_text = line[len("# text = "):].strip()
        elif line.startswith("# sent_counter = "):
            v_num = int(line.split("=")[1].strip())
            verses.setdefault(v_num, []).append(cur_text or "")

    dcs_bg[ch_num] = {v: " ".join(parts) for v, parts in sorted(verses.items())}
    print(f"  BG.{ch_num:02d}: {len(dcs_bg[ch_num])} verses (min={min(dcs_bg[ch_num])}, max={max(dcs_bg[ch_num])})")

total_dcs = sum(len(v) for v in dcs_bg.values())
print(f"\nTotal DCS Bhagavad Gita verses: {total_dcs}")
with open("data/raw/dcs_bg/dcs_bg_700.json", "w", encoding="utf-8") as f:
    json.dump(dcs_bg, f, ensure_ascii=False, indent=2)
