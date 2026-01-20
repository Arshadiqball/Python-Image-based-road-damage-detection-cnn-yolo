"""
YOLO model for road damage detection.
"""
from ultralytics import YOLO
from PIL import Image
import numpy as np
from typing import Dict, List
import os


class RoadDamageYOLO:
    """YOLO-based road damage detector."""
    
    def __init__(self, model_path: str = None):
        """
        Initialize YOLO model.
        
        Args:
            model_path: Path to trained YOLO model weights (optional)
        """
        self.device = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'
        
        # Load YOLO model
        if model_path and os.path.exists(model_path):
            self.model = YOLO(model_path)
        else:
            # Use pre-trained YOLOv8 as base (can be fine-tuned)
            self.model = YOLO('yolov8n.pt')
        
        # Damage classes (customize based on your training)
        self.classes = ['crack', 'pothole', 'patch', 'alligator_crack']
    
    def predict(self, image: Image.Image, conf_threshold: float = 0.25) -> Dict:
        """
        Predict road damage from image using YOLO.
        
        Args:
            image: PIL Image object
            conf_threshold: Confidence threshold for detections
        
        Returns:
            Dictionary with predictions including bounding boxes
        """
        # Convert PIL to numpy array
        img_array = np.array(image)
        
        # Run YOLO inference
        results = self.model(img_array, conf=conf_threshold)
        
        # Parse results
        detections = []
        boxes = []
        labels = []
        scores = []
        
        if len(results) > 0 and results[0].boxes is not None:
            boxes_data = results[0].boxes
            
            for i in range(len(boxes_data)):
                # Get box coordinates
                box = boxes_data.xyxy[i].cpu().numpy()
                confidence = float(boxes_data.conf[i].cpu().numpy())
                class_id = int(boxes_data.cls[i].cpu().numpy())
                
                # Get class name
                class_name = self.model.names[class_id] if hasattr(self.model, 'names') else f'Class_{class_id}'
                
                boxes.append(box.tolist())
                labels.append(class_name)
                scores.append(confidence)
                
                detections.append({
                    'bbox': box.tolist(),
                    'class': class_name,
                    'confidence': confidence
                })
        
        results_dict = {
            'detections': detections,
            'num_detections': len(detections),
            'boxes': boxes,
            'labels': labels,
            'scores': scores,
            'model_type': 'YOLO'
        }
        
        return results_dict


def load_yolo_model(model_path: str = None) -> RoadDamageYOLO:
    """Load YOLO model instance."""
    return RoadDamageYOLO(model_path=model_path)

