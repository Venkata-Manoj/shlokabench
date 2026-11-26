import urllib.request
import json
import os

base_url = "https://raw.githubusercontent.com/rahular/itihasa/gh-pages/res"
for fname in ["ramayana.json", "mahabharata.json"]:
    out_path = os.path.join("data/raw", fname)
    if not os.path.exists(out_path):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(f"{base_url}/{fname}", out_path)

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

print("=== RAMAYANA.JSON ===")
print("Top keys:", list(ram.keys()))
ram_total = 0
for vol, chapters in ram.items():
    v_count = sum(len(c.get("sn", [])) for c in chapters)
    ram_total += v_count
    sample_keys = list(chapters[0].keys()) if chapters else []
    print(f"  {vol}: {len(chapters)} chapters, {v_count} verses | keys: {sample_keys}")
print(f"Ramayana total verses: {ram_total}")

print("\n=== MAHABHARATA.JSON ===")
print("Top keys:", list(mbh.keys()))
mbh_total = 0
parvas_seen = []
for vol, chapters in mbh.items():
    v_count = sum(len(c.get("sn", [])) for c in chapters)
    mbh_total += v_count
    sample_keys = list(chapters[0].keys()) if chapters else []
    for c in chapters:
        p = c.get("parva", "UNKNOWN")
        if not parvas_seen or parvas_seen[-1][0] != p:
            parvas_seen.append((p, vol, c.get("chapter")))
    print(f"  {vol}: {len(chapters)} chapters, {v_count} verses | keys: {sample_keys}")
print(f"Mahabharata total verses: {mbh_total}")
print(f"Combined total: {ram_total + mbh_total}")

print("\n=== MAHABHARATA PARVA TRANSITIONS (first 25) ===")
for item in parvas_seen[:25]:
    print(" ", item)
print(f"Total parva segments: {len(parvas_seen)}")
