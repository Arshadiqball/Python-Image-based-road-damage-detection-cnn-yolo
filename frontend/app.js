// Road Damage Detection Frontend - LinkedIn Style

const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const predictBtn = document.getElementById('predictBtn');
const modelSelect = document.getElementById('modelSelect');
const resultsSection = document.getElementById('resultsSection');
const previewImage = document.getElementById('previewImage');
const predictionsContent = document.getElementById('predictionsContent');
const loading = document.getElementById('loading');
const error = document.getElementById('error');
const errorMessage = document.getElementById('errorMessage');
const modelTag = document.getElementById('modelTag');
const modelBadges = document.querySelectorAll('.model-badge');

let selectedFile = null;

// Model badge selection
modelBadges.forEach(badge => {
    badge.addEventListener('click', () => {
        const model = badge.dataset.model;
        modelSelect.value = model;
        updateModelBadges(model);
    });
});

// Update model badges visual state
function updateModelBadges(selectedModel) {
    modelBadges.forEach(badge => {
        if (badge.dataset.model === selectedModel) {
            badge.classList.add('active');
        } else {
            badge.classList.remove('active');
        }
    });
}

// Model select change
modelSelect.addEventListener('change', (e) => {
    updateModelBadges(e.target.value);
});

// Upload area click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// File input change
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        handleFile(file);
    }
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        handleFile(file);
    }
});

// Handle file selection
function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showError('Please select an image file');
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        showError('File size must be less than 10MB');
        return;
    }

    selectedFile = file;
    predictBtn.disabled = false;
    
    // Update button text
    const buttonText = predictBtn.querySelector('.button-text');
    buttonText.textContent = 'Analyze Image';

    // Preview image
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        resultsSection.style.display = 'none';
        hideError();
    };
    reader.readAsDataURL(file);
}

// Predict button click
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) {
        showError('Please select an image first');
        return;
    }

    const modelType = modelSelect.value;
    await predictDamage(selectedFile, modelType);
});

// Predict damage
async function predictDamage(file, modelType) {
    loading.style.display = 'block';
    resultsSection.style.display = 'none';
    hideError();
    predictBtn.disabled = true;
    
    // Update button state
    const buttonText = predictBtn.querySelector('.button-text');
    buttonText.textContent = 'Analyzing...';

    try {
        const formData = new FormData();
        formData.append('image', file);
        formData.append('model_type', modelType);

        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json();
            throw new Error(errorData.detail || 'Prediction failed');
        }

        const predictions = await response.json();
        displayResults(predictions, modelType);

    } catch (err) {
        showError(err.message || 'An error occurred during prediction');
    } finally {
        loading.style.display = 'none';
        predictBtn.disabled = false;
        buttonText.textContent = 'Analyze Image';
    }
}

// Display results
function displayResults(predictions, modelType) {
    predictionsContent.innerHTML = '';
    
    // Update model tag
    const modelNames = {
        'resnet': 'ResNet',
        'efficientnet': 'EfficientNet',
        'yolo': 'YOLO'
    };
    modelTag.textContent = modelNames[modelType] || modelType;

    if (modelType === 'yolo') {
        // YOLO results with detections
        if (predictions.annotated_image) {
            previewImage.src = predictions.annotated_image;
        }

        const countDiv = document.createElement('div');
        countDiv.className = 'detection-count';
        countDiv.textContent = `Found ${predictions.num_detections} damage detection${predictions.num_detections !== 1 ? 's' : ''}`;
        predictionsContent.appendChild(countDiv);

        if (predictions.detections && predictions.detections.length > 0) {
            predictions.detections.forEach((detection, index) => {
                const item = createDetectionItem(detection, index === 0);
                predictionsContent.appendChild(item);
            });
        } else {
            const noDetection = document.createElement('div');
            noDetection.className = 'prediction-item';
            noDetection.innerHTML = '<div class="prediction-class">No damage detected</div><div class="prediction-confidence">The road appears to be in good condition</div>';
            predictionsContent.appendChild(noDetection);
        }
    } else {
        // ResNet/EfficientNet classification results
        const primaryItem = document.createElement('div');
        primaryItem.className = 'prediction-item primary';
        
        const classDiv = document.createElement('div');
        classDiv.className = 'prediction-class';
        classDiv.textContent = predictions.predicted_class;
        
        const confidenceDiv = document.createElement('div');
        confidenceDiv.className = 'prediction-confidence';
        confidenceDiv.textContent = `${(predictions.confidence * 100).toFixed(1)}% confidence`;
        
        const barContainer = document.createElement('div');
        barContainer.className = 'confidence-bar';
        const barFill = document.createElement('div');
        barFill.className = 'confidence-fill';
        barFill.style.width = `${predictions.confidence * 100}%`;
        barContainer.appendChild(barFill);
        
        primaryItem.appendChild(classDiv);
        primaryItem.appendChild(confidenceDiv);
        primaryItem.appendChild(barContainer);
        
        predictionsContent.appendChild(primaryItem);

        // Other predictions
        if (predictions.all_predictions && predictions.all_predictions.length > 1) {
            const otherDiv = document.createElement('div');
            otherDiv.style.marginTop = '16px';
            otherDiv.style.paddingTop = '16px';
            otherDiv.style.borderTop = '1px solid var(--border-color)';
            
            const otherTitle = document.createElement('div');
            otherTitle.style.fontSize = '14px';
            otherTitle.style.fontWeight = '600';
            otherTitle.style.color = 'var(--text-secondary)';
            otherTitle.style.marginBottom = '12px';
            otherTitle.textContent = 'Other possibilities:';
            otherDiv.appendChild(otherTitle);
            
            predictions.all_predictions.slice(1).forEach(pred => {
                const item = createPredictionItem(pred);
                otherDiv.appendChild(item);
            });
            
            predictionsContent.appendChild(otherDiv);
        }
    }

    // Smooth scroll to results
    resultsSection.style.display = 'block';
    setTimeout(() => {
        resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }, 100);
}

// Create prediction item
function createPredictionItem(prediction) {
    const item = document.createElement('div');
    item.className = 'prediction-item';
    
    const classDiv = document.createElement('div');
    classDiv.className = 'prediction-class';
    classDiv.textContent = prediction.class;
    
    const confidenceDiv = document.createElement('div');
    confidenceDiv.className = 'prediction-confidence';
    confidenceDiv.textContent = `${(prediction.confidence * 100).toFixed(1)}% confidence`;
    
    const barContainer = document.createElement('div');
    barContainer.className = 'confidence-bar';
    const barFill = document.createElement('div');
    barFill.className = 'confidence-fill';
    barFill.style.width = `${prediction.confidence * 100}%`;
    barContainer.appendChild(barFill);
    
    item.appendChild(classDiv);
    item.appendChild(confidenceDiv);
    item.appendChild(barContainer);
    
    return item;
}

// Create detection item (for YOLO)
function createDetectionItem(detection, isPrimary = false) {
    const item = document.createElement('div');
    item.className = isPrimary ? 'detection-item' : 'detection-item';
    
    const classDiv = document.createElement('div');
    classDiv.className = 'detection-class';
    classDiv.textContent = detection.class.charAt(0).toUpperCase() + detection.class.slice(1);
    
    const confidenceDiv = document.createElement('div');
    confidenceDiv.className = 'detection-confidence';
    confidenceDiv.textContent = `${(detection.confidence * 100).toFixed(1)}% confidence`;
    
    item.appendChild(classDiv);
    item.appendChild(confidenceDiv);
    
    return item;
}

// Show error
function showError(message) {
    errorMessage.textContent = message;
    error.style.display = 'block';
    error.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Hide error
function hideError() {
    error.style.display = 'none';
}

// Initialize
updateModelBadges(modelSelect.value);
