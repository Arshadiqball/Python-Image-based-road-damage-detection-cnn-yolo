"""
Image processing utilities for road damage detection.
"""
import numpy as np
from PIL import Image
import cv2


def preprocess_image(image: Image.Image, target_size: tuple = (224, 224)) -> np.ndarray:
    """
    Preprocess image for model inference.
    
    Args:
        image: PIL Image object
        target_size: Target size (width, height)
    
    Returns:
        Preprocessed image as numpy array
    """
    # Resize image
    image = image.resize(target_size, Image.LANCZOS)
    
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Normalize to [0, 1]
    img_array = img_array.astype(np.float32) / 255.0
    
    return img_array


def preprocess_for_resnet(image: Image.Image) -> np.ndarray:
    """Preprocess image for ResNet model."""
    img_array = preprocess_image(image, (224, 224))
    # ResNet expects (batch, height, width, channels)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def preprocess_for_efficientnet(image: Image.Image) -> np.ndarray:
    """Preprocess image for EfficientNet model."""
    img_array = preprocess_image(image, (224, 224))
    # EfficientNet expects (batch, channels, height, width)
    img_array = np.transpose(img_array, (2, 0, 1))
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def preprocess_for_yolo(image: Image.Image) -> np.ndarray:
    """Preprocess image for YOLO model."""
    # YOLO can handle various sizes, but 640x640 is standard
    img_array = np.array(image)
    return img_array


def draw_bounding_boxes(image: np.ndarray, boxes: list, labels: list, scores: list) -> np.ndarray:
    """
    Draw bounding boxes on image.
    
    Args:
        image: Image as numpy array
        boxes: List of bounding boxes [[x1, y1, x2, y2], ...]
        labels: List of labels
        scores: List of confidence scores
    
    Returns:
        Image with bounding boxes drawn
    """
    img_copy = image.copy()
    
    for box, label, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = map(int, box)
        
        # Draw rectangle
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw label
        label_text = f"{label}: {score:.2f}"
        cv2.putText(img_copy, label_text, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    return img_copy

