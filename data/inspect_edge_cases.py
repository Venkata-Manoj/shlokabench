import json

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

print("=== 1. RAMAYANA vol-iii[120..127] ===")
for i in range(120, 128):
    c = ram["vol-iii"][i]
    print(f"  idx={i} | raw_ch={c['chapter']!r} | verses={len(c['sn'])} | first_en={c['en'][0][:75]}")

print("\n=== 2. MAHABHARATA vol-iii[243..249] ===")
for i in range(243, 250):
    c = mbh["vol-iii"][i]
    print(f"  idx={i} | raw_ch={c['chapter']!r} | parva={c.get('parva')!r} | verses={len(c['sn'])}")

print("\n=== 3. MAHABHARATA vol-iv[13..18] ===")
for i in range(13, 19):
    c = mbh["vol-iv"][i]
    print(f"  idx={i} | raw_ch={c['chapter']!r} | parva={c.get('parva')!r} | verses={len(c['sn'])} | first_en={c['en'][0][:65]}")
