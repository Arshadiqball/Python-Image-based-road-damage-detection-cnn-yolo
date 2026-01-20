# Image-Based Road Damage Detection

A comprehensive web application for detecting road damage using deep learning models: ResNet, EfficientNet, and YOLO.

![Demo](demo.png)

*Professional LinkedIn-inspired UI for road damage detection*

## Features

- **Multiple Model Support**: Choose between ResNet, EfficientNet, or YOLO for damage detection
- **Web Interface**: User-friendly web UI for uploading images and viewing results
- **Real-time Inference**: Fast API-based backend for model predictions
- **Visualization**: Display detected damage with bounding boxes and confidence scores

## Project Structure

```
model-resnet-efficientnet-yolo/
├── backend/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   ├── models/
│   │   ├── __init__.py
│   │   ├── resnet_model.py  # ResNet implementation
│   │   ├── efficientnet_model.py  # EfficientNet implementation
│   │   └── yolo_model.py    # YOLO implementation
│   └── utils/
│       ├── __init__.py
│       └── image_processing.py
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── models/                   # Place trained models here
├── uploads/                  # Temporary image storage
├── demo.png                  # Application screenshot
├── requirements.txt
└── README.md
```

## Installation

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download pre-trained models or train your own and place them in the `models/` directory.

## Usage

1. Start the backend server:
```bash
python run.py
```

Or alternatively:
```bash
cd backend
python main.py
```

2. Open your browser and navigate to:
```
http://localhost:8000
```

3. Upload an image of a road and select a model to use for detection.

The application features a modern, LinkedIn-inspired user interface with:
- Clean, professional design
- Interactive model selection sidebar
- Drag-and-drop image upload
- Real-time damage detection results
- Visual feedback and animations

## Models

### ResNet
- Classification-based approach for damage detection
- Returns damage type and confidence score

### EfficientNet
- Efficient architecture for damage classification
- Optimized for accuracy and speed

### YOLO
- Object detection model
- Provides bounding boxes around detected damage areas

## API Endpoints

- `GET /`: Serve frontend
- `POST /api/predict`: Upload image and get predictions
  - Parameters: `image` (file), `model_type` (resnet/efficientnet/yolo)

## Development

To add custom models or modify the detection logic, edit the respective model files in `backend/models/`.

## License

MIT License

