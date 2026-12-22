from datasets import load_dataset
import time

print("Testing dataset loading...")
try:
    dataset = load_dataset(
        "poloclub/diffusiondb",
        "large_random_1k",
        split="train",
        streaming=True,
        trust_remote_code=True
    )
    print("Stream initialized. Fetching first item...")
    start_time = time.time()
    for item in dataset:
        print(f"Success! Item keys: {item.keys()}")
        print(f"Time taken: {time.time() - start_time:.2f}s")
        break
except Exception as e:
    print(f"Error: {e}")
