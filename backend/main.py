"""
FastAPI backend for Road Damage Detection.
"""
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io
import os
import base64
import numpy as np
from pathlib import Path

from .models.resnet_model import load_resnet_model
from .models.efficientnet_model import load_efficientnet_model
from .models.yolo_model import load_yolo_model
from .utils.image_processing import draw_bounding_boxes

# Get project root directory
BASE_DIR = Path(__file__).parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

app = FastAPI(title="Road Damage Detection API")

# Create necessary directories
UPLOADS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Initialize models (lazy loading)
resnet_model = None
efficientnet_model = None
yolo_model = None


def get_model(model_type: str):
    """Get model instance (lazy loading)."""
    global resnet_model, efficientnet_model, yolo_model
    
    if model_type == "resnet":
        if resnet_model is None:
            model_path = MODELS_DIR / "resnet_road_damage.pth"
            resnet_model = load_resnet_model(str(model_path) if model_path.exists() else None)
        return resnet_model
    elif model_type == "efficientnet":
        if efficientnet_model is None:
            model_path = MODELS_DIR / "efficientnet_road_damage.pth"
            efficientnet_model = load_efficientnet_model(str(model_path) if model_path.exists() else None)
        return efficientnet_model
    elif model_type == "yolo":
        if yolo_model is None:
            model_path = MODELS_DIR / "yolo_road_damage.pt"
            yolo_model = load_yolo_model(str(model_path) if model_path.exists() else None)
        return yolo_model
    else:
        raise ValueError(f"Unknown model type: {model_type}")


@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the frontend."""
    index_path = FRONTEND_DIR / "index.html"
    with open(index_path, "r") as f:
        return HTMLResponse(content=f.read())




@app.post("/api/predict")
async def predict_damage(
    image: UploadFile = File(...),
    model_type: str = Form("resnet")
):
    """
    Predict road damage from uploaded image.
    
    Args:
        image: Uploaded image file
        model_type: Model to use (resnet, efficientnet, yolo)
    
    Returns:
        JSON response with predictions
    """
    try:
        # Validate model type
        if model_type not in ["resnet", "efficientnet", "yolo"]:
            raise HTTPException(status_code=400, detail="Invalid model type")
        
        # Read image
        image_data = await image.read()
        pil_image = Image.open(io.BytesIO(image_data))
        
        # Convert to RGB if needed
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Get model and predict
        model = get_model(model_type)
        predictions = model.predict(pil_image)
        
        # For YOLO, add visualization
        if model_type == "yolo" and predictions.get('detections'):
            img_array = np.array(pil_image)
            img_with_boxes = draw_bounding_boxes(
                img_array,
                predictions['boxes'],
                predictions['labels'],
                predictions['scores']
            )
            
            # Convert to base64 for frontend
            result_image = Image.fromarray(img_with_boxes.astype(np.uint8))
            buffered = io.BytesIO()
            result_image.save(buffered, format="JPEG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            predictions['annotated_image'] = f"data:image/jpeg;base64,{img_base64}"
        
        return JSONResponse(content=predictions)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "message": "Road Damage Detection API is running"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

