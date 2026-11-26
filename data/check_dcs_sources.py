from huggingface_hub import hf_hub_download, HfApi
import urllib.request
import json

readme_path = hf_hub_download("rahular/itihasa", "README.md", repo_type="dataset")
with open(readme_path, "r", encoding="utf-8") as f:
    print("=== itihasa README.md ===")
    print(f.read()[:1500])

api = HfApi()
print("\n=== HF datasets matching 'dcs' or 'sanskrit' ===")
for ds in api.list_datasets(search="sanskrit", limit=15):
    print(" ", ds.id)

url = "https://api.github.com/repos/OliverHellwig/sanskrit/contents/dcs/data/conllu/files"
req = urllib.request.Request(url, headers={"User-Agent": "ShlokaBench"})
try:
    with urllib.request.urlopen(req, timeout=15) as resp:
        items = json.loads(resp.read().decode("utf-8"))
        matches = [i["name"] for i in items if any(k in i["name"].lower() for k in ["rām", "ram", "mahā", "maha", "bhagavad"])]
        print("\n=== OliverHellwig/sanskrit GitHub matching text folders ===")
        print(" ", matches)
except Exception as e:
    print("\nGitHub API check error:", e)