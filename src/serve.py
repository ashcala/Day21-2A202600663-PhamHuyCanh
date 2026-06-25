from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google.cloud import storage
import joblib
import os

app = FastAPI()

# Đọc tên bucket từ biến môi trường
GCS_BUCKET = os.environ.get("GCS_BUCKET", "canhph-mlops-bucket")
GCS_MODEL_KEY = "models/model.pkl"
MODEL_PATH = os.path.expanduser("~/models/model.pkl")


def download_model():
    """Tải file model.pkl từ GCS về máy khi server khởi động."""
    try:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        if os.path.exists("/opt/mlops-lab/sa-key.json"):
            client = storage.Client.from_service_account_json("/opt/mlops-lab/sa-key.json")
        else:
            client = storage.Client()
        bucket = client.bucket(GCS_BUCKET)
        blob = bucket.blob(GCS_MODEL_KEY)
        blob.download_to_filename(MODEL_PATH)
        print("Model downloaded successfully.")
    except Exception as e:
        print(f"Warning: Failed to download model. Details: {e}")
        # In real scenario we might fail fast here, but we let it pass for local testing if model doesn't exist yet
        pass


# Gọi hàm này khi module được import
download_model()

# We only load model if it exists to allow the app to start without model for initial health check
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None


class PredictRequest(BaseModel):
    features: list[float]


@app.get("/health")
def health():
    """Endpoint kiểm tra sức khỏe server."""
    # 2.6.6: Trả về dict
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    """Endpoint suy luận."""
    # 2.6.7: Kiểm tra độ dài features
    if len(req.features) != 12:
        raise HTTPException(status_code=400, detail="Expected 12 features (wine quality)")

    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    # 2.6.8: Gọi model.predict
    preds = model.predict([req.features])
    pred_val = int(preds[0])

    # 2.6.9: Trả về kết quả
    labels = {0: "thấp", 1: "trung_bình", 2: "cao"}
    return {"prediction": pred_val, "label": labels.get(pred_val, "unknown")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
