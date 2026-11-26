import json
import re
from difflib import SequenceMatcher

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

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

with open("data/raw/dcs_bg/dcs_bg_700.json", "r", encoding="utf-8") as f:
    dcs_bg = json.load(f)

STD_COUNTS = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 34, 27, 20, 24, 28, 78]
assert sum(STD_COUNTS) == 700

alignment = {}
all_covered_once = []
all_omitted = []
failures = []
THRESHOLD = 0.75

for ch_idx in range(1, 19):
    dutt_verses = mbh["vol-iv"][24 + ch_idx]["sn"]
    dcs_ch = {int(k): v for k, v in dcs_bg[str(ch_idx)].items()}
    v_max = STD_COUNTS[ch_idx - 1]
    assert max(dcs_ch) == v_max, f"BG.{ch_idx:02d} max {max(dcs_ch)} != {v_max}"

    ref_skels = {v: skel_iast(dcs_ch[v]) if v in dcs_ch else "" for v in range(1, v_max + 1)}
    d_skels = [skel_dev(s) for s in dutt_verses]
    N, M = len(dutt_verses), v_max

    sim = [[0.0] * M for _ in range(N)]
    for i in range(N):
        ds = d_skels[i]
        for j in range(M):
            rs = ref_skels[j + 1]
            if not rs:
                sim[i][j] = 0.35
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
            span_sim = -1.0  # CE-omitted Vulgate verse (no DCS reference text)

        for pv in part_verses:
            assert pv not in partition_assigned, f"Double-counted BG.{ch_idx:02d}.{pv:02d}"
            partition_assigned.add(pv)
            all_covered_once.append(f"BG.{ch_idx:02d}.{pv:02d}")

        entry = {
            "dutt_row": i + 1,
            "primary_verse": v_start,
            "vulgate_verses": eval_span,
            "partition_verses": part_verses,
            "span_similarity": span_sim,
            "sn": dutt_verses[i].strip(),
        }
        ch_map.append(entry)
        if 0.0 <= span_sim < THRESHOLD:
            failures.append((f"BG.{ch_idx:02d}.{v_start:02d}", eval_span, span_sim, dutt_verses[i].strip()[:90]))

    for v in range(1, M + 1):
        if v not in partition_assigned:
            all_omitted.append(f"BG.{ch_idx:02d}.{v:02d}")

    alignment[ch_idx] = ch_map

expected_all = {f"BG.{c:02d}.{v:02d}" for c in range(1, 19) for v in range(1, STD_COUNTS[c - 1] + 1)}
assert len(all_covered_once) == len(set(all_covered_once)), "Duplicate in covered_once!"
assert len(all_omitted) == len(set(all_omitted)), "Duplicate in omitted!"
assert set(all_covered_once).isdisjoint(set(all_omitted)), "Overlap between covered and omitted!"
assert set(all_covered_once) | set(all_omitted) == expected_all, "Partition mismatch!"
assert len(all_covered_once) + len(all_omitted) == 700

merged_rows = [
    (c, item["dutt_row"], [f"BG.{c:02d}.{v:02d}" for v in item["partition_verses"]])
    for c in range(1, 19) for item in alignment[c] if len(item["partition_verses"]) > 1
]
extra_from_merges = sum(len(x[2]) - 1 for x in merged_rows)

print("=== STRICT 700-VERSE BG ACCOUNTING TEST: PASSED ===")
print(f"Dutt BG rows: {sum(len(alignment[c]) for c in range(1, 19))}")
print(f"Extra verses absorbed in merged rows: +{extra_from_merges} (across {len(merged_rows)} merged rows)")
print(f"Explicitly omitted verses: +{len(all_omitted)} -> {all_omitted}")
print(f"Total accounted for: 682 + {extra_from_merges} + {len(all_omitted)} = {682 + extra_from_merges + len(all_omitted)}")

print("\n=== MERGED DUTT ROWS ===")
for c, r, span in merged_rows:
    print(f"  BG.{c:02d} dutt_row={r:02d}: {span}")

print("\n=== BG.01.26..28 & BG.02.47 CHECK ===")
for c, r in [(1, 26), (1, 27), (2, 46)]:
    it = alignment[c][r - 1]
    print(f"  BG.{c:02d} dutt_row={r:02d} -> span={it['vulgate_verses']} | sim={it['span_similarity']}")

print(f"\n=== ALIGNMENT FAILURES BELOW THRESHOLD ({THRESHOLD}) : {len(failures)} rows ===")
for vid, span, sim_val, prev in failures:
    print(f"  {vid} (span={span}, sim={sim_val:.3f}): {prev}")

with open("data/raw/dcs_bg/bg_alignment.json", "w", encoding="utf-8") as f:
    json.dump(alignment, f, ensure_ascii=False, indent=2)
