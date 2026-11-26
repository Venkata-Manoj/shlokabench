import json

STD_COUNTS = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 34, 27, 20, 24, 28, 78]
EXPLICIT_QUARANTINE = {
    *(f"BG.01.{v:02d}" for v in range(27, 38)),
    "BG.11.41",
    "BG.15.03",
}

with open("data/raw/dcs_bg/bg_alignment.json", "r", encoding="utf-8") as f:
    bg_align = json.load(f)

# Relaxed test: check coverage across all vulgate_verses spans
covered_counts = {}
for c in range(1, 19):
    for item in bg_align[str(c)]:
        for v in item["vulgate_verses"]:
            vid = f"BG.{c:02d}.{v:02d}"
            covered_counts[vid] = covered_counts.get(vid, 0) + 1

expected_all = {f"BG.{c:02d}.{v:02d}" for c in range(1, 19) for v in range(1, STD_COUNTS[c - 1] + 1)}
overlaps = sorted([vid for vid, cnt in covered_counts.items() if cnt > 1])
unlisted = sorted(list(expected_all - set(covered_counts.keys())))

# Flag any row whose span overlaps or sits adjacent to a gap/unlisted ID
flagged_bg_ids = set(EXPLICIT_QUARANTINE)
for c in range(1, 19):
    items = bg_align[str(c)]
    for idx, item in enumerate(items):
        vid = f"BG.{c:02d}.{item['primary_verse']:02d}"
        span_vids = [f"BG.{c:02d}.{v:02d}" for v in item["vulgate_verses"]]
        if any(sv in overlaps or sv in unlisted for sv in span_vids):
            flagged_bg_ids.add(vid)
        # Also flag row immediately preceding an unlisted ID (half-verse drift boundary)
        max_v = max(item["vulgate_verses"])
        if f"BG.{c:02d}.{max_v + 1:02d}" in unlisted:
            flagged_bg_ids.add(vid)

records = []
with open("data/processed/corpus.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        r["align_flag"] = (r["work"] == "BG" and r["verse_id"] in flagged_bg_ids)
        records.append(r)

with open("data/processed/corpus.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

flagged_list = sorted(r["verse_id"] for r in records if r["align_flag"])
print("=== BG QUARANTINE & COVERAGE CHECK ===")
print(f"Total records: {len(records)}")
print(f"Overlapping BG IDs (covered >1x): {overlaps}")
print(f"Unlisted BG IDs (half-verse drift / omitted): {unlisted}")
print(f"Quarantined BG rows (align_flag=True): {len(flagged_list)} -> {flagged_list}")
print(f"Clean BG rows available for Phase 2 gold citations: {682 - len(flagged_list)}")
