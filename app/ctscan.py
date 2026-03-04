import os
import torch
import numpy as np
import pydicom
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import densenet121

# ============================
# CONFIG
# ============================

DEVICE = "cpu"   # no GPU
IMAGE_SIZE = 224

# CheXpert 14 labels
LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices"
]

# ============================
# LOAD MODEL
# ============================

def load_model():

    model = densenet121(pretrained=True)

    # Replace classifier for CheXpert (14 classes)
    model.classifier = torch.nn.Linear(model.classifier.in_features, 14)

    model.eval()
    model.to(DEVICE)

    return model


# ============================
# LOAD CT DICOM FOLDER
# ============================

def load_ct_slices(folder_path):

    slices = []

    for file in os.listdir(folder_path):
        if file.endswith(".dcm"):
            path = os.path.join(folder_path, file)
            ds = pydicom.dcmread(path)

            # Only CT
            if ds.Modality != "CT":
                continue

            slices.append(ds)

    if len(slices) == 0:
        raise ValueError("No CT slices found.")

    # Sort by InstanceNumber
    slices.sort(key=lambda x: int(getattr(x, "InstanceNumber", 0)))

    images = []

    for s in slices:
        image = s.pixel_array.astype(np.float32)

        # Convert to HU
        slope = getattr(s, "RescaleSlope", 1)
        intercept = getattr(s, "RescaleIntercept", 0)
        image = image * slope + intercept

        # Lung window
        min_hu = -1000
        max_hu = 400
        image = np.clip(image, min_hu, max_hu)
        image = (image - min_hu) / (max_hu - min_hu)

        images.append(image)

    return images


# ============================
# PREPROCESS FOR DENSENET
# ============================

def preprocess_slice(image):

    image = torch.from_numpy(image).float().unsqueeze(0)

    image = torch.nn.functional.interpolate(
        image.unsqueeze(0),
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    # Convert 1 channel → 3 channel
    image = image.repeat(3, 1, 1)

    # ImageNet normalization
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3,1,1)

    image = (image - mean) / std

    return image.unsqueeze(0)
# ============================
# RUN INFERENCE
# ============================

def run_inference(folder_path):

    print("Loading model...")
    model = load_model()

    print("Reading CT slices...")
    slices = load_ct_slices(folder_path)

    print("Total CT slices:", len(slices))

    # Reduce slices for CPU speed
    slices = slices[::3]

    all_probs = []

    with torch.no_grad():
        for img in slices:
            input_tensor = preprocess_slice(img)
            output = model(input_tensor)
            probs = torch.sigmoid(output)[0].cpu().numpy()
            all_probs.append(probs)

    all_probs = np.array(all_probs)

    final_probs = np.mean(all_probs, axis=0)

    print("\n===== FULL PROBABILITY BREAKDOWN =====")

    results = list(zip(LABELS, final_probs))

    # Sort by probability (descending)
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)

    for label, score in results_sorted:
            print(f"{label:30s} : {score:.4f}")

    # -----------------------------
    # TOP 3 PREDICTIONS
    # -----------------------------
    print("\n===== TOP 3 PREDICTIONS =====")

    for i in range(3):
        label, score = results_sorted[i]
        print(f"{i+1}. {label}  -->  {score:.4f} ({score*100:.2f}%)")


# ============================
# ENTRY
# ============================

# ============================
# WEB SERVER INTEGRATION
# ============================
def predict_ct_folder(folder_path):
    """Called by Flask to process uploaded DICOM files and return the top prediction."""
    model = load_model()
    slices = load_ct_slices(folder_path)
    
    # Reduce slices for CPU speed (vital for live demos)
    slices = slices[::3]
    all_probs = []

    with torch.no_grad():
        for img in slices:
            input_tensor = preprocess_slice(img)
            output = model(input_tensor)
            probs = torch.sigmoid(output)[0].cpu().numpy()
            all_probs.append(probs)

    all_probs = np.array(all_probs)
    final_probs = np.mean(all_probs, axis=0)

    results = list(zip(LABELS, final_probs))
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    
    # Return the #1 most likely disease and its confidence score
    top_disease = results_sorted[0][0]
    top_score = round(results_sorted[0][1] * 100, 2)
    
    return top_disease, top_score