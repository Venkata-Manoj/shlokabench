import json
import re
from collections import defaultdict
from difflib import SequenceMatcher

DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
DEV_MAP = {
    'अ':'a','आ':'a','इ':'i','ई':'i','उ':'u','ऊ':'u','ऋ':'r','ॠ':'r','ऌ':'l',
    'ए':'e','ऐ':'ai','ओ':'o','औ':'au',
    'ा':'a','ि':'i','ी':'i','ु':'u','ू':'u','ृ':'r','ॄ':'r','ॢ':'l',
    'े':'e','ै':'ai','ो':'o','ौ':'au','ं':'m','ः':'h','ँ':'m','्':'',
    'क':'k','ख':'kh','ग':'g','घ':'gh','ङ':'n',
    'च':'c','छ':'ch','ज':'j','झ':'jh','ञ':'n',
    'ट':'t','ठ':'th','ड':'d','ढ':'dh','ण':'n',
    'त':'t','थ':'th','द':'d','ध':'dh','न':'n',
    'प':'p','फ':'ph','ब':'b','भ':'bh','म':'m',
    'य':'y','र':'r','ल':'l','व':'v',
    'श':'s','ष':'s','स':'s','ह':'h',
    'ॐ':'om','ऽ':''
}

ID_REGEX = re.compile(
    r"^(?:(?P<work>RAM|MBH)\.(?P<book>\d{2})\.(?P<chapter>\d{3})(?P<chapter_suffix>_\d+)?\.(?P<verse>\d{3})|(?P<bg_work>BG)\.(?P<bg_chapter>\d{2})\.(?P<bg_verse>\d{2}))$"
)

def skel_dev(text: str) -> str:
    t = re.sub(r"^(धृतराष्ट्र|सञ्जय|संजय|अर्जुन|श्रीभगवान्|श्रीभगवान)\s*उवाच\s*", "", text.strip())
    return "".join(DEV_MAP[ch] for ch in t if ch in DEV_MAP)

def skel_iast(text: str) -> str:
    t = text.lower()
    t = re.sub(r"^(dhṛtarāṣṭra|saṃjaya|sanjaya|arjuna|śrībhagavān)\s+uvāca\s*", "", t)
    for a, b in [
        ('ā','a'),('ī','i'),('ū','u'),('ṛ','r'),('ṝ','r'),('ḷ','l'),
        ('ṃ','m'),('ṁ','m'),('ḥ','h'),('ṅ','n'),('ñ','n'),('ṇ','n'),
        ('ṭ','t'),('ḍ','d'),('ś','s'),('ṣ','s'),('w','v')
    ]:
        t = t.replace(a, b)
    return re.sub(r"[^a-z]", "", t)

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
    if s.lower().startswith("bhagavadgita parva"):
        return "Bhagavadgita Parva"
    return s.title() if s else None

def normalize_ch_str(raw_ch: str) -> str:
    s = str(raw_ch or "").strip()
    if re.fullmatch(r"[0-9O]+", s):
        s = s.replace("O", "0")
    return s

def norm_sn_for_dup(sn: str) -> str:
    return re.sub(r"[।॥०-९0-9\s\.,;:'\"\-–—\(\)\[\]\?]+", "", sn)

# 1. Clean dcs_bg_700.json (remove erroneous MBh 6.22 placeholders for BG 1.1 and BG 2.1-4)
with open("data/raw/dcs_bg/dcs_bg_700.json", "r", encoding="utf-8") as f:
    dcs_bg = json.load(f)

dcs_bg["1"].pop("1", None)
for k in ["1", "2", "3", "4"]:
    dcs_bg["2"].pop(k, None)

with open("data/raw/dcs_bg/dcs_bg_700.json", "w", encoding="utf-8") as f:
    json.dump(dcs_bg, f, ensure_ascii=False, indent=2)

with open("data/raw/ramayana.json", "r", encoding="utf-8") as f:
    ram = json.load(f)

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

# 2. Run strict 700-verse BG alignment & verification
STD_COUNTS = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 34, 27, 20, 24, 28, 78]
assert sum(STD_COUNTS) == 700

bg_align = {}
all_covered_once = []
all_omitted = []
failures = []
THRESHOLD = 0.75

for ch_idx in range(1, 19):
    dutt_verses = mbh["vol-iv"][24 + ch_idx]["sn"]
    dcs_ch = {int(k): v for k, v in dcs_bg[str(ch_idx)].items()}
    v_max = STD_COUNTS[ch_idx - 1]
    assert max(dcs_ch) == v_max

    ref_skels = {v: skel_iast(dcs_ch[v]) if v in dcs_ch else "" for v in range(1, v_max + 1)}
    d_skels = [skel_dev(s) for s in dutt_verses]
    N, M = len(dutt_verses), v_max

    sim = [[0.0] * M for _ in range(N)]
    for i in range(N):
        ds = d_skels[i]
        for j in range(M):
            rs = ref_skels[j + 1]
            if not rs:
                sim[i][j] = 0.45
                continue
            cmp_len = min(len(ds), int(len(rs) * 1.15))
            s_pref = SequenceMatcher(None, ds[:cmp_len], rs).ratio()
            s_suf = SequenceMatcher(None, ds[:cmp_len], rs[len(rs)//2:]).ratio() if len(ds) < len(rs) * 0.7 else 0.0
            sim[i][j] = max(s_pref, s_suf)

    NEG = -1e9
    dp = [[NEG] * M for _ in range(N)]
    parent = [[-1] * M for _ in range(N)]
    for j in range(M):
        dp[0][j] = sim[0][j] - 0.12 * j

    for i in range(1, N):
        for j in range(M):
            best_val, best_prev = NEG, -1
            for prev_j in range(j):
                skip = j - prev_j - 1
                val = dp[i - 1][prev_j] + sim[i][j] - 0.12 * skip
                if val > best_val:
                    best_val, best_prev = val, prev_j
            dp[i][j] = best_val
            parent[i][j] = best_prev

    end_j = max(range(M), key=lambda j: dp[N - 1][j] - 0.12 * (M - 1 - j))
    starts = [0] * N
    cur = end_j
    for i in range(N - 1, -1, -1):
        starts[i] = cur + 1
        cur = parent[i][cur]

    ch_map = []
    partition_assigned = set()
    for i, v_start in enumerate(starts):
        next_start = starts[i + 1] if i + 1 < N else (M + 1)
        ds = d_skels[i]
        eval_span = [v_start]
        part_verses = [v_start]

        v_cand = v_start + 1
        consumed_len = len(ref_skels[v_start]) if ref_skels[v_start] else 60
        while v_cand <= min(M, next_start):
            rem_ds = ds[int(consumed_len * 0.85):]
            rs_cand = ref_skels[v_cand]
            if len(rem_ds) >= 18:
                if rs_cand:
                    head_len = min(len(rem_ds), len(rs_cand))
                    overlap_score = SequenceMatcher(None, rem_ds[:head_len], rs_cand[:head_len]).ratio()
                else:
                    overlap_score = 0.70 if v_cand < next_start else 0.0
                if overlap_score >= 0.62:
                    if v_cand not in eval_span:
                        eval_span.append(v_cand)
                    if v_cand < next_start:
                        part_verses.append(v_cand)
                    consumed_len += len(rs_cand) if rs_cand else 60
                    v_cand += 1
                    continue
            break

        avail_refs = [ref_skels[v] for v in eval_span if ref_skels[v]]
        if avail_refs:
            concat_ref = "".join(avail_refs)
            span_sim = round(SequenceMatcher(None, ds, concat_ref).ratio(), 3)
        else:
            span_sim = None  # CE-omitted verse (no DCS reference text)

        for pv in part_verses:
            assert pv not in partition_assigned
            partition_assigned.add(pv)
            all_covered_once.append(f"BG.{ch_idx:02d}.{pv:02d}")

        ch_map.append({
            "dutt_row": i + 1,
            "primary_verse": v_start,
            "vulgate_verses": eval_span,
            "partition_verses": part_verses,
            "span_similarity": span_sim,
            "sn": dutt_verses[i].strip(),
        })
        if span_sim is not None and span_sim < THRESHOLD:
            failures.append((f"BG.{ch_idx:02d}.{v_start:02d}", eval_span, span_sim, dutt_verses[i].strip()[:95]))

    for v in range(1, M + 1):
        if v not in partition_assigned:
            all_omitted.append(f"BG.{ch_idx:02d}.{v:02d}")

    bg_align[ch_idx] = ch_map

expected_all = {f"BG.{c:02d}.{v:02d}" for c in range(1, 19) for v in range(1, STD_COUNTS[c - 1] + 1)}
assert len(all_covered_once) == len(set(all_covered_once))
assert len(all_omitted) == len(set(all_omitted))
assert set(all_covered_once).isdisjoint(set(all_omitted))
assert set(all_covered_once) | set(all_omitted) == expected_all
assert len(all_covered_once) + len(all_omitted) == 700

with open("data/raw/dcs_bg/bg_alignment.json", "w", encoding="utf-8") as f:
    json.dump(bg_align, f, ensure_ascii=False, indent=2)

# 3. Rebuild full corpus.jsonl with dup_cluster_id and cleaned BG.18 sub_book
records = []
seen_ids = set()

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
            continue
        ch_int = int(normalize_ch_str(ch_obj["chapter"]))
        seen_ch[ch_int] = seen_ch.get(ch_int, 0) + 1
        ch_suffix = None if seen_ch[ch_int] == 1 else f"_{seen_ch[ch_int]}"
        ch_tag = f"{ch_int:03d}{ch_suffix or ''}"

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            sn_raw, en_raw = sn.strip(), en.strip()
            verse_id = f"RAM.{kanda_num:02d}.{ch_tag}.{v_idx:03d}"
            assert ID_REGEX.fullmatch(verse_id) and verse_id not in seen_ids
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
                "dup_cluster_id": None,
                "sn": sn_raw,
                "en": en_raw,
                "alt_id": None,
                "source_file": "ramayana.json",
                "source_row": f"{vol}:ch_idx={idx}:v_idx={v_idx-1}",
            })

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
        bg_ch_map = bg_align[bg_ch] if is_bg else None

        for v_idx, (sn, en) in enumerate(zip(ch_obj["sn"], ch_obj["en"]), 1):
            sn_raw, en_raw = sn.strip(), en.strip()
            mbh_id = f"MBH.{parva_num:02d}.{ch_tag}.{v_idx:03d}"

            if is_bg:
                entry = bg_ch_map[v_idx - 1]
                v_list = entry["vulgate_verses"]
                p_verse = entry["primary_verse"]
                verse_id = f"BG.{bg_ch:02d}.{p_verse:02d}"
                span_ids = [f"BG.{bg_ch:02d}.{v:02d}" for v in v_list]
                work_code, book_name, alt_id = "BG", "Bhagavad Gita", mbh_id
                chap_num, chap_suf, verse_num = bg_ch, None, p_verse
                mv = is_multi_verse(sn_raw) or (len(span_ids) > 1)
            else:
                verse_id, span_ids = mbh_id, [mbh_id]
                work_code, book_name, alt_id = "MBH", parva_name, None
                chap_num, chap_suf, verse_num = ch_int, ch_suffix, v_idx
                mv = is_multi_verse(sn_raw)

            assert ID_REGEX.fullmatch(verse_id) and verse_id not in seen_ids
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
                "dup_cluster_id": None,
                "sn": sn_raw,
                "en": en_raw,
                "alt_id": alt_id,
                "source_file": "mahabharata.json",
                "source_row": f"{vol}:ch_idx={idx}:v_idx={v_idx-1}",
            })

# Assign dup_cluster_id on normalized Sanskrit near-duplicates
norm_groups = defaultdict(list)
for i, r in enumerate(records):
    ns = norm_sn_for_dup(r["sn"])
    if ns:
        norm_groups[ns].append(i)

cluster_num = 0
dup_row_total = 0
for ns, idxs in norm_groups.items():
    if len(idxs) > 1:
        cluster_num += 1
        cid = f"DUP.{cluster_num:03d}"
        dup_row_total += len(idxs)
        for i in idxs:
            records[i]["dup_cluster_id"] = cid

with open("data/processed/corpus.jsonl", "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

merged_rows = [
    (c, item["dutt_row"], [f"BG.{c:02d}.{v:02d}" for v in item["partition_verses"]])
    for c in range(1, 19) for item in bg_align[c] if len(item["partition_verses"]) > 1
]
extra_from_merges = sum(len(x[2]) - 1 for x in merged_rows)

print("=== FINAL BG 700-VERSE ACCOUNTING ===")
print(f"682 Dutt rows + {extra_from_merges} merged verses (in {len(merged_rows)} rows) + {len(all_omitted)} omitted verses = {682 + extra_from_merges + len(all_omitted)}")
print(f"Omitted verses ({len(all_omitted)}): {all_omitted}")
print(f"dup_cluster_id assigned: {cluster_num} clusters covering {dup_row_total} rows")
print(f"BG.18 sub_book sample: {next(r['sub_book'] for r in records if r['verse_id'] == 'BG.18.51')!r}")

print(f"\n=== TRUE BG ALIGNMENT FAILURES BELOW {THRESHOLD} ({len(failures)} rows) ===")
for vid, span, sim_val, prev in failures:
    print(f"  {vid} (span={span}, sim={sim_val:.3f}): {prev}")
