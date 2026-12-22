import os
import requests
from tqdm import tqdm
import time

SAVE_DIR = "stylegan_faces"
NUM_IMAGES = 500

os.makedirs(SAVE_DIR, exist_ok=True)

url = "https://thispersondoesnotexist.com/"

headers = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "image/webp,image/apng,image/*,*/*;q=0.8",
    "Referer": "https://thispersondoesnotexist.com/"
}

def download_images():
    for i in tqdm(range(NUM_IMAGES)):
        try:
            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code == 200:
                filename = os.path.join(SAVE_DIR, f"face_{i}.jpg")
                with open(filename, "wb") as f:
                    f.write(response.content)
            else:
                print(f"Failed at {i}, status code: {response.status_code}")

            time.sleep(1.5)  # avoid blocking

        except Exception as e:
            print(f"Error at {i}: {e}")
            time.sleep(2)

if __name__ == "__main__":
    download_images()