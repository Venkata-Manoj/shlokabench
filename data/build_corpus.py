import json
import random
import re

random.seed(42)

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
ID_REGEX = re.compile(
    r"^(?:(?P<work>RAM|MBH)\.(?P<book>\d{2})\.(?P<chapter>\d{3})(?P<chapter_suffix>_\d+)?\.(?P<verse>\d{3})|(?P<bg_work>BG)\.(?P<bg_chapter>\d{2})\.(?P<bg_verse>\d{2}))$"
)

def extract_printed_verse(sn: str):
    m = re.search(r"[।॥\s]*([०-९0-9]+)[।॥\s]*$", sn.strip())
    if not m:
        return None
    val = int(m.group(1).translate(DEV_DIGITS))
    return val if val > 0 else None

def is_multi_verse(sn: str) -> bool:
    core = re.sub(r"[।॥\s०-९0-9]+$", "", sn.strip())
    return "॥" in core

def clean_sub_book(sb):
    if not sb:
        return None
    s = re.sub(r"\s+", " ", str(sb)).strip()
    return s.title() if s else None

def normalize_ch_str(raw_ch: str) -> str:
    s = str(raw_ch or "").strip()
    if re.fullmatch(r"[0-9O]+", s):
        s = s.replace("O", "0")
    return s

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

with open("data/raw/dcs_bg/bg_alignment.json", "r", encoding="utf-8") as f:
    bg_align = json.load(f)

records = []
seen_ids = set()
skipped_duplicates = []

# 1. Valmiki Ramayana (Itihasa row-indexed per sarga)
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
        if idx > start and ch_obj["sn"] == ram[vol][idx - 1]["sn"] and ch_obj["en"] == ram[vol][idx - 1]["en"]:
            skipped_duplicates.append(f"RAM {vol}[{idx}] ch={ch_obj['chapter']} ({len(ch_obj['sn'])} verses)")
            continue

        ch_int = int(normalize_ch_str(ch_obj["chapter"]))
        seen_ch[ch_int] = seen_ch.get(ch_int, 0) + 1
        ch_suffix = None if seen_ch[ch_int] == 1 else f"_{seen_ch[ch_int]}"
        ch_tag = f"{ch_int:03d}{ch_suffix or ''}"

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            sn_raw = sn.strip()
            en_raw = en.strip()
            verse_id = f"RAM.{kanda_num:02d}.{ch_tag}.{v_idx:03d}"
            assert ID_REGEX.fullmatch(verse_id), f"Invalid ID format: {verse_id}"
            assert verse_id not in seen_ids, f"Duplicate ID: {verse_id}"
            seen_ids.add(verse_id)

            records.append({
                "verse_id": verse_id,
                "work": "RAM",
                "book": kanda_name,
                "sub_book": None,
                "chapter": ch_int,
                "chapter_suffix": ch_suffix,
                "verse": v_idx,
                "printed_verse": extract_printed_verse(sn_raw),
                "multi_verse": is_multi_verse(sn_raw),
                "verse_span": [verse_id],
                "sn": sn_raw,
                "en": en_raw,
                "alt_id": None,
                "source_file": "ramayana.json",
                "source_row": f"{vol}:ch_idx={idx}:v_idx={v_idx-1}",
            })

# 2. Mahabharata + Bhagavad Gita (Vulgate 700-verse aligned via DCS)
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
        ch_int = int(normalize_ch_str(ch_obj["chapter"]))
        seen_ch[ch_int] = seen_ch.get(ch_int, 0) + 1
        ch_suffix = None if seen_ch[ch_int] == 1 else f"_{seen_ch[ch_int]}"
        ch_tag = f"{ch_int:03d}{ch_suffix or ''}"

        is_bg = (vol == "vol-iv" and 25 <= idx <= 42)
        bg_ch = (idx - 25 + 1) if is_bg else None
        bg_ch_map = bg_align[str(bg_ch)] if is_bg else None

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            sn_raw = sn.strip()
            en_raw = en.strip()
            mbh_id = f"MBH.{parva_num:02d}.{ch_tag}.{v_idx:03d}"

            if is_bg:
                entry = bg_ch_map[v_idx - 1]
                v_list = entry["vulgate_verses"]
                p_verse = entry["primary_verse"]
                verse_id = f"BG.{bg_ch:02d}.{p_verse:02d}"
                span_ids = [f"BG.{bg_ch:02d}.{v:02d}" for v in v_list]
                work_code = "BG"
                book_name = "Bhagavad Gita"
                alt_id = mbh_id
                chap_num = bg_ch
                chap_suf = None
                verse_num = p_verse
                mv = is_multi_verse(sn_raw) or (len(span_ids) > 1)
            else:
                verse_id = mbh_id
                span_ids = [verse_id]
                work_code = "MBH"
                book_name = parva_name
                alt_id = None
                chap_num = ch_int
                chap_suf = ch_suffix
                verse_num = v_idx
                mv = is_multi_verse(sn_raw)

            assert ID_REGEX.fullmatch(verse_id), f"Invalid ID format: {verse_id}"
            assert verse_id not in seen_ids, f"Duplicate ID: {verse_id}"
            seen_ids.add(verse_id)

            records.append({
                "verse_id": verse_id,
                "work": work_code,
                "book": book_name,
                "sub_book": clean_sub_book(ch_obj.get("parva")),
                "chapter": chap_num,
                "chapter_suffix": chap_suf,
                "verse": verse_num,
                "printed_verse": extract_printed_verse(sn_raw),
                "multi_verse": mv,
                "verse_span": span_ids,
                "sn": sn_raw,
                "en": en_raw,
                "alt_id": alt_id,
                "source_file": "mahabharata.json",
                "source_row": f"{vol}:ch_idx={idx}:v_idx={v_idx-1}",
            })

out_path = "data/processed/corpus.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

counts = {}
mv_counts = {}
pv_counts = {}
for r in records:
    w = r["work"]
    counts[w] = counts.get(w, 0) + 1
    if r["multi_verse"]:
        mv_counts[w] = mv_counts.get(w, 0) + 1
    if r["printed_verse"] is not None:
        pv_counts[w] = pv_counts.get(w, 0) + 1

print("=== G1b CORPUS BUILD SUMMARY ===")
print(f"Total unique records: {len(records)}")
print(f"Counts by work: {counts}")
print(f"Printed verse present by work: {pv_counts} (total={sum(pv_counts.values())}, {sum(pv_counts.values())/len(records)*100:.2f}%)")
print(f"multi_verse=True by work: {mv_counts} (total={sum(mv_counts.values())}, {sum(mv_counts.values())/len(records)*100:.2f}%)")
print(f"Schema keys: {list(records[0].keys())}")

print("\n=== 5 BG SAMPLES (INCLUDING BG.02.47) ===")
bg_recs = [r for r in records if r["work"] == "BG"]
bg_2_47 = next(r for r in bg_recs if r["verse_id"] == "BG.02.47")
bg_others = [r for r in random.sample(bg_recs, 10) if r["verse_id"] != "BG.02.47"][:4]
for s in [bg_2_47] + bg_others:
    print(json.dumps(s, ensure_ascii=False))

print("\n=== 5 MULTI_VERSE SAMPLES ===")
mv_recs = [r for r in records if r["multi_verse"]]
for s in random.sample(mv_recs, 5):
    print(json.dumps(s, ensure_ascii=False))