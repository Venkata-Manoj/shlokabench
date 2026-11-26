import urllib.request
import urllib.parse
import json

def fetch_text(url, max_bytes=4000):
    parts = urllib.parse.urlsplit(url)
    safe_url = urllib.parse.urlunsplit((
        parts.scheme,
        parts.netloc,
        urllib.parse.quote(parts.path, safe="/"),
        parts.query,
        parts.fragment
    ))
    req = urllib.request.Request(safe_url, headers={"User-Agent": "ShlokaBench"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read(max_bytes).decode("utf-8", errors="replace")

# 1. Inspect rahular/itihasa gh-pages/res files
for fname in ["combined.csv", "ramayana.json", "mahabharata.json"]:
    url = f"https://raw.githubusercontent.com/rahular/itihasa/gh-pages/res/{fname}"
    print(f"=== itihasa gh-pages/res/{fname} (first 1200 chars) ===")
    try:
        print(fetch_text(url, 1200))
    except Exception as e:
        print("Error:", e)
    print()

# 2. Inspect properly encoded DCS CoNLL-U file header
dcs_url = "https://raw.githubusercontent.com/OliverHellwig/sanskrit/master/dcs/data/conllu/files/Rāmāyaṇa/Rāmāyaṇa-0000-Rām, Bā, 1-1067.conllu"
print("=== DCS Rāmāyaṇa-0000 header (first 1500 chars) ===")
print(fetch_text(dcs_url, 1500))