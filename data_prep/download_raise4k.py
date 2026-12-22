import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm
import random
import time

csv_path = "RAISE_4k.csv"
out_dir = Path("raise_4k_images")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)

url_col = "TIFF"
name_col = "File"

# Filter valid URLs
df = df[df[url_col].astype(str).str.startswith("http")].copy()

# 🔥 SAMPLE SIZE (CHANGE THIS)
SAMPLE_SIZE = 4000  # choose 1000–4000

df = df.sample(n=min(SAMPLE_SIZE, len(df)), random_state=42)

def download_with_retry(url, path, retries=3):
    for attempt in range(retries):
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            return True
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                print(f"❌ Failed: {path.name} -> {e}")
                return False

for _, row in tqdm(df.iterrows(), total=len(df)):
    url = str(row[url_col]).strip()
    file_stem = str(row[name_col]).strip()

    out_file = out_dir / f"{file_stem}.TIF"

    if out_file.exists() and out_file.stat().st_size > 0:
        continue

    download_with_retry(url, out_file)

print("✅ Download complete!")
