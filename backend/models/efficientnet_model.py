"""
EfficientNet model for road damage detection.
"""
import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet
from PIL import Image
import numpy as np
from typing import Dict
import os


class RoadDamageEfficientNet:
    """EfficientNet-based road damage classifier."""
    
    def __init__(self, model_path: str = None, num_classes: int = 4, model_name: str = 'efficientnet-b0'):
        """
        Initialize EfficientNet model.
        
        Args:
            model_path: Path to trained model weights (optional)
            num_classes: Number of damage classes (default: 4)
            model_name: EfficientNet variant (default: 'efficientnet-b0')
        """
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained EfficientNet
        self.model = EfficientNet.from_pretrained(model_name)
        
        # Replace final layer for classification
        num_features = self.model._fc.in_features
        self.model._fc = nn.Linear(num_features, num_classes)
        
        # Load custom weights if provided
        if model_path and os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.to(self.device)
        self.model.eval()
        
        # Damage classes
        self.classes = ['No Damage', 'Crack', 'Pothole', 'Multiple Damage']
    
    def predict(self, image: Image.Image) -> Dict:
        """
        Predict road damage from image.
        
        Args:
            image: PIL Image object
        
        Returns:
            Dictionary with predictions
        """
        # Preprocess image
        from ..utils.image_processing import preprocess_for_efficientnet
        img_array = preprocess_for_efficientnet(image)
        
        # Convert to tensor
        img_tensor = torch.from_numpy(img_array).float().to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Get top predictions
        top_probs, top_indices = torch.topk(probabilities, k=min(3, self.num_classes), dim=1)
        
        results = {
            'predicted_class': self.classes[predicted.item()],
            'confidence': confidence.item(),
            'all_predictions': [
                {
                    'class': self.classes[idx],
                    'confidence': prob.item()
                }
                for prob, idx in zip(top_probs[0], top_indices[0])
            ],
            'model_type': 'EfficientNet'
        }
        
        return results


def load_efficientnet_model(model_path: str = None) -> RoadDamageEfficientNet:
    """Load EfficientNet model instance."""
    return RoadDamageEfficientNet(model_path=model_path)

