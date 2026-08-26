import os
import json
import numpy as np
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

CATALOG_DIR = "catalog/train"   # folder containing category subfolders
OUTPUT_EMBEDDINGS = "catalog_embeddings.npy"
OUTPUT_METADATA = "catalog_metadata.json"

print("Loading CLIP model...")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("Model loaded.")

def get_image_embedding(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():  # we're not training, so skip tracking gradients (faster, less memory)
        features = model.get_image_features(**inputs)

    # Depending on the transformers version installed, this call can return
    # either a plain tensor, or a wrapped output object containing the tensor.
    # Handle both so the script works either way.
    if hasattr(features, "image_embeds"):
        features = features.image_embeds
    elif hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif not torch.is_tensor(features):
        raise TypeError(f"Unexpected output type from get_image_features: {type(features)}")

    # Normalize the vector to length 1 -- this makes comparing vectors later
    # a simple dot product instead of full cosine similarity math.
    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].numpy()

embeddings = []
metadata = []  # parallel list: metadata[i] describes embeddings[i]

categories = sorted(os.listdir(CATALOG_DIR))
print(f"Found categories: {categories}")

for category in categories:
    category_path = os.path.join(CATALOG_DIR, category)
    if not os.path.isdir(category_path):
        continue

    filenames = os.listdir(category_path)
    print(f"Processing '{category}': {len(filenames)} images")

    for i, filename in enumerate(filenames):
        image_path = os.path.join(category_path, filename)
        try:
            image = Image.open(image_path).convert("RGB")
            embedding = get_image_embedding(image)

            embeddings.append(embedding)
            metadata.append({
                "path": image_path.replace("\\", "/"),  # normalize for URLs later
                "category": category,
            })

            if i % 50 == 0:
                print(f"  {i}/{len(filenames)}")
        except Exception as e:
            print(f"  Skipping {image_path}: {e}")

# Stack all embeddings into one big 2D array: (num_images, 512)
embeddings_array = np.stack(embeddings)

np.save(OUTPUT_EMBEDDINGS, embeddings_array)
with open(OUTPUT_METADATA, "w") as f:
    json.dump(metadata, f)

print(f"Done. Saved {len(metadata)} embeddings to {OUTPUT_EMBEDDINGS} and {OUTPUT_METADATA}")