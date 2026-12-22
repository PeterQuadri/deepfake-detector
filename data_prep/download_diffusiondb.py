import os
import requests
import zipfile
from tqdm import tqdm

SAVE_DIR = "diffusiondb_images"
os.makedirs(SAVE_DIR, exist_ok=True)

NUM_CHUNKS = 10  # 10 chunks x 1000 images = 10,000 images

print(f"Downloading {NUM_CHUNKS * 1000} AI images directly from HuggingFace...")

for i in range(1, NUM_CHUNKS + 1):
    part_str = f"{i:06d}"
    url = f"https://huggingface.co/datasets/poloclub/diffusiondb/resolve/main/diffusiondb-large-part-1/part-{part_str}.zip"
    zip_path = f"part-{part_str}.zip"
    
    print(f"\n--- Processing Part {i}/{NUM_CHUNKS} ---")
    response = requests.get(url, stream=True)
    
    if response.status_code != 200:
        print(f"Failed to find {zip_path}, stopping.")
        break
        
    total_size = int(response.headers.get('content-length', 0))

    # Download with progress bar
    with open(zip_path, 'wb') as file, tqdm(
        desc=f"Downloading {zip_path}",
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)

    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(SAVE_DIR)

    # Cleanup
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print(f"Cleaned up {zip_path}.")

print(f"\nAll operations complete! Images are in ./{SAVE_DIR}")