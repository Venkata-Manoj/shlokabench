import json
import re
from difflib import SequenceMatcher

# Minimal Devanagari -> IAST-like phonetic skeleton for Sanskrit alignment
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
    # Strip speaker prefixes like धृतराष्ट्र उवाच / श्रीभगवानुवाच / अर्जुन उवाच / संजय उवाच
    t = re.sub(r"^(धृतराष्ट्र|सञ्जय|संजय|अर्जुन|श्रीभगवान्|श्रीभगवान)\s*उवाच\s*", "", text.strip())
    out = []
    for ch in t:
        if ch in DEV_MAP:
            out.append(DEV_MAP[ch])
    return "".join(out)

def skel_iast(text: str) -> str:
    t = text.lower()
    t = re.sub(r"^(dhṛtarāṣṭra|saṃjaya|sanjaya|arjuna|śrībhagavān)\s+uvāca\s*", "", t)
    # Normalize IAST diacritics and sandhi endings to match Devanagari skeleton
    rep = [
        ('ā','a'),('ī','i'),('ū','u'),('ṛ','r'),('ṝ','r'),('ḷ','l'),
        ('ṃ','m'),('ṁ','m'),('ḥ','h'),('ṅ','n'),('ñ','n'),('ṇ','n'),
        ('ṭ','t'),('ḍ','d'),('ś','s'),('ṣ','s'),('w','v')
    ]
    for a, b in rep:
        t = t.replace(a, b)
    t = re.sub(r"[^a-z]", "", t)
    return t

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

with open("data/raw/dcs_bg/dcs_bg_700.json", "r", encoding="utf-8") as f:
    dcs_bg = json.load(f)

# Vulgate verse counts per chapter (sum = 700)
VULGATE_COUNTS = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 35, 27, 20, 24, 28, 78]

alignment = {}
unmatched_vulgate = []
merged_dutt = []

for ch_idx in range(1, 19):
    dutt_ch = mbh["vol-iv"][24 + ch_idx]
    dutt_verses = dutt_ch["sn"]
    dcs_ch = {int(k): v for k, v in dcs_bg[str(ch_idx)].items()}
    v_max = VULGATE_COUNTS[ch_idx - 1]

    # Build reference skeletons for 1..v_max
    # Note: in Ch 13, Vulgate has 35 verses (CE omits Vulgate 13.1, shifting DCS 1..34 -> Vulgate 2..35)
    ref_skels = {}
    for v_num in range(1, v_max + 1):
        dcs_key = (v_num - 1) if (ch_idx == 13 and v_num > 1) else v_num
        if dcs_key in dcs_ch and not (ch_idx == 13 and v_num == 1):
            ref_skels[v_num] = skel_iast(dcs_ch[dcs_key])
        else:
            ref_skels[v_num] = ""

    # Monotonic alignment of Dutt rows (1..len(dutt_verses)) to Vulgate verse numbers (1..v_max)
    ch_map = []
    cur_v = 1
    for d_idx, sn in enumerate(dutt_verses, 1):
        d_sk = skel_dev(sn)
        # Search window around expected position
        best_v = cur_v
        best_score = -1.0
        for cand_v in range(max(1, cur_v - 1), min(v_max, cur_v + 4) + 1):
            r_sk = ref_skels[cand_v]
            if not r_sk:
                continue
            # Compare against prefix of d_sk (in case Dutt merged two verses into one row)
            cmp_len = min(len(d_sk), int(len(r_sk) * 1.25))
            score = SequenceMatcher(None, d_sk[:cmp_len], r_sk).ratio()
            if score > best_score:
                best_score = score
                best_v = cand_v

        # Check if Dutt row also contains the next verse (merged row)
        covered = [best_v]
        if best_v < v_max and len(d_sk) > len(ref_skels.get(best_v, "")) * 1.45:
            next_r = ref_skels.get(best_v + 1, "")
            if next_r:
                tail_sk = d_sk[len(ref_skels[best_v]):]
                if SequenceMatcher(None, tail_sk, next_r).ratio() > 0.55:
                    covered.append(best_v + 1)
                    merged_dutt.append((ch_idx, d_idx, covered, sn[:80]))

        ch_map.append({
            "dutt_row": d_idx,
            "vulgate_verses": covered,
            "primary_verse": covered[0],
            "score": round(best_score, 3),
            "sn_preview": sn[:70]
        })
        cur_v = covered[-1] + 1

    covered_set = {v for item in ch_map for v in item["vulgate_verses"]}
    missing = [v for v in range(1, v_max + 1) if v not in covered_set]
    for m in missing:
        unmatched_vulgate.append(f"BG.{ch_idx:02d}.{m:02d}")

    alignment[ch_idx] = ch_map
    print(f"BG.{ch_idx:02d}: Dutt={len(dutt_verses):2d}, Vulgate={v_max:2d} | missing={missing} | min_score={min(x['score'] for x in ch_map):.2f}")

print(f"\nTotal unmatched Vulgate verses ({len(unmatched_vulgate)}): {unmatched_vulgate}")
print(f"Total merged Dutt rows ({len(merged_dutt)}):")
for m in merged_dutt:
    print(" ", m)

# Verify BG.02.47 specifically
bg2_47 = [x for x in alignment[2] if 47 in x["vulgate_verses"]]
print("\nBG.02.47 alignment check:", bg2_47)

with open("data/raw/dcs_bg/bg_alignment.json", "w", encoding="utf-8") as f:
    json.dump(alignment, f, ensure_ascii=False, indent=2)
