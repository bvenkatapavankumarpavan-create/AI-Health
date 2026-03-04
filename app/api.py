import tensorflow as tf
from PIL import Image
from io import BytesIO
import numpy as np

IMG_SIZE = (224, 224)

MODEL_PATH = "app/models/chest_xray_model.keras"

class XRayPredictor:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH)

    def predict(self, image_bytes):
        transformed_image = self._transform_image(image_bytes)
        if transformed_image is None:
            return {"error": "Error processing image"}

        predictions = self.model.predict(transformed_image)[0]  # Get first prediction
        all_labels = [
            "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
            "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
            "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"
        ]
        
        # --- THE SYNC FIX ---
        # The heatmap is drawn based on the highest probability (argmax).
        # We must make the text output match that exact same disease.
        max_index = int(np.argmax(predictions))
        top_disease = all_labels[max_index]
        
        # Calculate percentage for the UI presentation
        confidence_percentage = float(predictions[max_index]) * 100

        # Lowered threshold to 15% to account for imbalanced medical tensor models
        if predictions[max_index] > 0.15:
            final_text = f"{top_disease} (Confidence: {confidence_percentage:.1f}%)"
        else:
            final_text = "No Disease Detected"

        return {
            "prediction": [final_text]
        }

    def _transform_image(self, image_bytes):
        try:
            img = Image.open(BytesIO(image_bytes)).convert("RGB")  # Convert to RGB
            img = img.resize(IMG_SIZE)  # Resize to match model input
            img_array = np.array(img, dtype=np.float32)
            img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)  # Normalize
            img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
            return img_array
        except Exception as e:
            print(f"Error processing image: {e}")
            return None

if __name__ == "__main__":
    predictor = XRayPredictor()
    image_bytes = open("model_train/NIH_CHEST_XRAY/00000001_002.png", "rb").read()
    result = predictor.predict(image_bytes)
    print("Prediction:", result)
