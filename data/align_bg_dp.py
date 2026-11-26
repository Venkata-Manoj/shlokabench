import json
import re
import urllib.request
import urllib.parse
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

# 1. Fetch MBh 6.22 from DCS to get BG.01.01 and BG.02.01-04
p22 = "dcs/data/conllu/files/Mahābhārata/Mahābhārata-0882-MBh, 6, 22-7241.conllu"
raw_url = "https://raw.githubusercontent.com/OliverHellwig/sanskrit/master/" + urllib.parse.quote(p22)
req = urllib.request.Request(raw_url, headers={"User-Agent": "ShlokaBench"})
with urllib.request.urlopen(req, timeout=20) as resp:
    c22 = resp.read().decode("utf-8")

v22 = {}
cur_t = None
for line in c22.splitlines():
    if line.startswith("# text = "):
        cur_t = line[len("# text = "):].strip()
    elif line.startswith("# sent_counter = "):
        vn = int(line.split("=")[1].strip())
        v22.setdefault(vn, []).append(cur_t or "")
v22_joined = {vn: " ".join(parts) for vn, parts in sorted(v22.items())}
print("MBh 6.22 max sent_counter:", max(v22_joined))
for vn in range(max(v22_joined) - 6, max(v22_joined) + 1):
    print(f"  6.22.{vn}: {v22_joined[vn][:80]}")

with open("data/raw/dcs_bg/dcs_bg_700.json", "r", encoding="utf-8") as f:
    dcs_bg = json.load(f)

# Populate BG.01.01 and BG.02.01-04 from tail of MBh 6.22
m22 = max(v22_joined)
dcs_bg["1"]["1"] = v22_joined[m22 - 4]
for idx, vn in enumerate(range(m22 - 3, m22 + 1), 1):
    dcs_bg["2"][str(idx)] = v22_joined[vn]

with open("data/raw/mahabharata.json", "r", encoding="utf-8") as f:
    mbh = json.load(f)

VULGATE_COUNTS = [47, 72, 43, 42, 29, 47, 30, 28, 34, 42, 55, 20, 35, 27, 20, 24, 28, 78]

alignment = {}
unmatched_vulgate = []
merged_dutt = []

for ch_idx in range(1, 19):
    dutt_verses = mbh["vol-iv"][24 + ch_idx]["sn"]
    dcs_ch = {int(k): v for k, v in dcs_bg[str(ch_idx)].items()}
    v_max = VULGATE_COUNTS[ch_idx - 1]

    ref_skels = {}
    for v_num in range(1, v_max + 1):
        dcs_key = (v_num - 1) if (ch_idx == 13 and v_num > 1) else v_num
        if dcs_key in dcs_ch and not (ch_idx == 13 and v_num == 1):
            ref_skels[v_num] = skel_iast(dcs_ch[dcs_key])
        else:
            ref_skels[v_num] = ""

    N = len(dutt_verses)
    M = v_max
    d_skels = [skel_dev(s) for s in dutt_verses]

    # Precompute similarity matrix sim[i][j] (0-indexed: i in 0..N-1, j in 0..M-1)
    sim = [[0.0] * M for _ in range(N)]
    for i in range(N):
        ds = d_skels[i]
        for j in range(M):
            rs = ref_skels[j + 1]
            if not rs:
                sim[i][j] = 0.25  # neutral placeholder for CE-omitted BG.13.01
            else:
                cmp_len = min(len(ds), int(len(rs) * 1.25))
                sim[i][j] = SequenceMatcher(None, ds[:cmp_len], rs).ratio()

    # Global DP: map each Dutt row i (0..N-1) monotonically to a Vulgate verse j (0..M-1)
    NEG = -1e9
    dp = [[NEG] * M for _ in range(N)]
    parent = [[-1] * M for _ in range(N)]
    for j in range(M):
        dp[0][j] = sim[0][j] - 0.15 * j  # small penalty for skipping initial verses

    for i in range(1, N):
        for j in range(M):
            best_val = NEG
            best_prev = -1
            for prev_j in range(j):
                skip = (j - prev_j - 1)
                val = dp[i - 1][prev_j] + sim[i][j] - 0.15 * skip
                if val > best_val:
                    best_val = val
                    best_prev = prev_j
            dp[i][j] = best_val
            parent[i][j] = best_prev

    # Backtrack best end state
    end_j = max(range(M), key=lambda j: dp[N - 1][j] - 0.15 * (M - 1 - j))
    chosen = [0] * N
    cur = end_j
    for i in range(N - 1, -1, -1):
        chosen[i] = cur + 1  # 1-based Vulgate verse
        cur = parent[i][cur]

    # Check if any Dutt row spans 2 consecutive Vulgate verses (e.g., chosen[i] and chosen[i]+1)
    ch_map = []
    for i, v_start in enumerate(chosen):
        next_bound = chosen[i + 1] if i + 1 < N else (M + 1)
        covered = [v_start]
        ds = d_skels[i]
        rs1 = ref_skels.get(v_start, "")
        if v_start + 1 < next_bound and rs1 and len(ds) > len(rs1) * 1.45:
            rs2 = ref_skels.get(v_start + 1, "")
            if rs2:
                tail = ds[len(rs1):]
                if SequenceMatcher(None, tail, rs2).ratio() > 0.50:
                    covered.append(v_start + 1)
                    merged_dutt.append((ch_idx, i + 1, covered, dutt_verses[i][:80]))

        ch_map.append({
            "dutt_row": i + 1,
            "vulgate_verses": covered,
            "primary_verse": covered[0],
            "score": round(sim[i][v_start - 1], 3),
            "sn_preview": dutt_verses[i][:70]
        })

    covered_set = {v for item in ch_map for v in item["vulgate_verses"]}
    missing = [v for v in range(1, M + 1) if v not in covered_set]
    for m in missing:
        unmatched_vulgate.append(f"BG.{ch_idx:02d}.{m:02d}")

    alignment[ch_idx] = ch_map
    print(f"BG.{ch_idx:02d}: Dutt={N:2d}, Vulgate={M:2d} | missing={missing} | min_score={min(x['score'] for x in ch_map):.2f}")

print(f"\nTotal unmatched Vulgate verses ({len(unmatched_vulgate)}): {unmatched_vulgate}")
print(f"Total merged Dutt rows ({len(merged_dutt)}):")
for m in merged_dutt:
    print(" ", m)

bg2_47 = [x for x in alignment[2] if 47 in x["vulgate_verses"]]
print("\nBG.02.47 alignment check:", bg2_47)

with open("data/raw/dcs_bg/bg_alignment.json", "w", encoding="utf-8") as f:
    json.dump(alignment, f, ensure_ascii=False, indent=2)
