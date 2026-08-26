from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io
import json
import numpy as np
from transformers import CLIPProcessor, CLIPModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve catalog images so the frontend can display them via a URL,
# e.g. http://127.0.0.1:8000/catalog-images/train/dress/xyz.jpg
app.mount("/catalog-images", StaticFiles(directory="catalog"), name="catalog-images")

# Load the model ONCE when the server starts (not on every request —
# that would be slow, since loading it takes a few seconds).
print("Loading CLIP model... (first run downloads it, may take a minute)")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("Model loaded.")

# Load our pre-built catalog (from build_catalog.py)
print("Loading catalog...")
catalog_embeddings = np.load("catalog_embeddings.npy")  # shape: (num_images, 512)
with open("catalog_metadata.json") as f:
    catalog_metadata = json.load(f)
print(f"Catalog loaded: {len(catalog_metadata)} items")

# The candidate descriptions we'll compare the image against.
LABELS = [
    "a photo of a piece of clothing or fashion item",
    "a photo of a person's face",
    "a photo of an animal",
    "a photo of food",
    "a photo of a landscape or scenery",
    "a photo of an electronic device",
    "a random photo unrelated to clothing",
]

def get_image_embedding(image: Image.Image):
    inputs = processor(images=image, return_tensors="pt")
    features = model.get_image_features(**inputs)

    if hasattr(features, "image_embeds"):
        features = features.image_embeds
    elif hasattr(features, "pooler_output"):
        features = features.pooler_output

    features = features / features.norm(dim=-1, keepdim=True)
    return features[0].detach().numpy()

def classify_image(image: Image.Image):
    inputs = processor(text=LABELS, images=image, return_tensors="pt", padding=True)
    outputs = model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)[0]
    results = sorted(zip(LABELS, probs.tolist()), key=lambda x: x[1], reverse=True)
    return results

def find_similar(query_embedding, top_k=8):
    # Since every vector is normalized to length 1, a dot product IS the
    # cosine similarity -- higher means more similar (max is 1.0).
    similarities = catalog_embeddings @ query_embedding  # matrix-vector multiply: one score per catalog image

    # Get the indices of the top_k highest scores, highest first
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        item = catalog_metadata[idx]
        results.append({
            "category": item["category"],
            "image_url": f"http://127.0.0.1:8000/catalog-images/{item['path'].replace('catalog/', '')}",
            "similarity": round(float(similarities[idx]), 3),
        })
    return results

@app.get("/")
def read_root():
    return {"message": "Hello from the Fashion Finder backend!"}

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    results = classify_image(image)
    top_label, top_score = results[0]
    is_clothing = top_label == LABELS[0]

    response = {
        "filename": file.filename,
        "is_clothing": is_clothing,
        "top_label": top_label,
        "confidence": round(top_score, 3),
    }

    if is_clothing:
        query_embedding = get_image_embedding(image)
        response["similar_items"] = find_similar(query_embedding)

    return response