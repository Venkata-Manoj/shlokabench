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

# Populate BG.01.01 and BG.02.01-04 from MBh 6.22 if not already saved
with open("data/raw/dcs_bg/bg_01.conllu", "r", encoding="utf-8") as f:
    pass

print("=== INSPECT BG.13 START (DCS vs DUTT) ===")
print("DCS BG.13[1]:", dcs_bg["13"]["1"])
print("DCS BG.13[34]:", dcs_bg["13"]["34"])
print("Dutt BG.13[0]:", mbh["vol-iv"][37]["sn"][0])
print("Dutt BG.13[32]:", mbh["vol-iv"][37]["sn"][-1])

print("\n=== INSPECT BG.01 ROWS 20..36 (DUTT) ===")
for i in range(19, 36):
    print(f"  Dutt 1.{i+1:02d}: {mbh['vol-iv'][25]['sn'][i]}")
