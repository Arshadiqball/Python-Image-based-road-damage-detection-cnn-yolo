# Quick Start Guide

## Installation

1. **Create and activate virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies:**
```bash
# Option 1: Standard installation
pip install -r requirements.txt

# Option 2: If you encounter Pillow build errors (especially on Python 3.14+)
# Use the installation script
./install.sh

# Option 3: Manual fix for Pillow issues
pip install --upgrade pip setuptools wheel
pip install pillow
pip install -r requirements.txt
```

## Running the Application

### Option 1: Using the run script (Recommended)
```bash
python run.py
```

### Option 2: Using uvicorn directly
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

### Option 3: Using Python module
```bash
cd backend
python -m main
```

## Access the Application

Open your browser and navigate to:
```
http://localhost:8000
```

## Using the Application

1. **Upload an image:** Click the upload area or drag and drop a road image
2. **Select a model:** Choose between ResNet, EfficientNet, or YOLO
3. **Detect damage:** Click "Detect Damage" button
4. **View results:** See predictions with confidence scores

## Model Notes

- **ResNet & EfficientNet:** Classification models that predict damage type
- **YOLO:** Object detection model that provides bounding boxes around damage

**Note:** The models will use pre-trained weights initially. For better accuracy, train on your own road damage dataset and place the model files in the `models/` directory:
- `models/resnet_road_damage.pth`
- `models/efficientnet_road_damage.pth`
- `models/yolo_road_damage.pt`

## Troubleshooting

- **Pillow build errors (Python 3.14+):** If Pillow fails to build, try:
  ```bash
  pip install --upgrade pip setuptools wheel
  pip install pillow
  pip install -r requirements.txt
  ```
  Or use the provided `install.sh` script.

- **Import errors:** Make sure you're running from the project root directory

- **Model errors:** Models will use default pre-trained weights if custom models aren't found

- **Port already in use:** Change the port in `run.py` or use `--port` flag with uvicorn

- **Python version:** This project works best with Python 3.10-3.13. Python 3.14+ may have compatibility issues with some packages.

