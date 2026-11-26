# import json

# with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
#     ram = json.load(f)

# with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
#     mbh = json.load(f)

# print("=== RAMAYANA CHAPTER SEQUENCE & RESETS ===")
# for vol, chapters in ram.items():
#     ch_nums = [c["chapter"] for c in chapters]
#     resets = [(i, ch_nums[i], chapters[i]["en"][0][:70] if chapters[i]["en"] else "") 
#               for i in range(len(ch_nums)) if i == 0 or ch_nums[i] == "1" or (ch_nums[i].isdigit() and ch_nums[i-1].isdigit() and int(ch_nums[i]) <= int(ch_nums[i-1]))]
#     print(f"{vol} (total {len(chapters)}): first={ch_nums[0]}, last={ch_nums[-1]}")
#     for idx, ch, preview in resets:
#         print(f"  idx={idx} ch={ch}: {preview}")

# print("\n=== MAHABHARATA CHAPTER RESETS & BHAGAVAD GITA ===")
# for vol, chapters in mbh.items():
#     for i, c in enumerate(chapters):
#         ch = c["chapter"]
#         p = c.get("parva", "")
#         prev_ch = chapters[i-1]["chapter"] if i > 0 else None
#         is_reset = (i == 0) or (ch == "1") or (ch.isdigit() and prev_ch and prev_ch.isdigit() and int(ch) <= int(prev_ch))
#         is_gita = "GITA" in p.upper() or "BHAGAVAD" in p.upper()
#         if is_reset or is_gita:
#             print(f"{vol}[{i}] ch={ch} | parva={p} | desc={c.get('description','')[:40]} | verses={len(c['sn'])}")
import json

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

print("=== MAHABHARATA CHAPTER RESETS & BHAGAVAD GITA ===")
for vol, chapters in mbh.items():
    for i, c in enumerate(chapters):
        ch = str(c.get("chapter") or "")
        p = str(c.get("parva") or "")
        desc = str(c.get("description") or "")
        prev_ch = str(chapters[i-1].get("chapter") or "") if i > 0 else ""
        is_reset = (i == 0) or (ch == "1") or (ch.isdigit() and prev_ch.isdigit() and int(ch) <= int(prev_ch))
        is_gita = "GITA" in p.upper() or "BHAGAVAD" in p.upper() or "GITA" in desc.upper()
        if is_reset or is_gita:
            print(f"{vol}[{i}] ch={ch} | parva={p} | desc={desc[:45]} | verses={len(c['sn'])}")
