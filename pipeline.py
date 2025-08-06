import os
import argparse
import torch
import cv2
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

from models.crnn import CRNN
from models.resnet import create_resnet_model
from data.dataset import decode_prediction

def zscore_norm(vector):
    mean_val = np.mean(vector)
    std_dev = np.std(vector)
    if std_dev == 0:
        return np.zeros_like(vector)
    normalized_vector = (vector - mean_val) / std_dev
    return normalized_vector

def get_center(bbox):
    xmin, ymin, xmax, ymax = bbox
    x_center = (xmin + xmax) / 2
    y_center = (ymin + ymax) / 2
    return x_center, y_center

def load_crnn_model(model_path, device):
    # Define alphabet and mapping
    alphabet = '0123456789'
    alphabet_map = {char: i for i, char in enumerate(alphabet)}
    inverse_alphabet_map = {i: char for i, char in enumerate(alphabet)}
    
    # Initialize model
    model = CRNN(imgH=32, nc=3, nclass=len(alphabet_map), nh=256)
    
    # Load model weights
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, inverse_alphabet_map

def load_resnet_model(model_path, device):
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    class_to_idx = checkpoint['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Initialize model
    num_classes = len(class_to_idx)
    model = create_resnet_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, idx_to_class

def run_detection(image_path, detection_model_path, conf_threshold=0.25):
    """
    Run YOLOv9 detection on the input image
    
    Args:
        image_path: Path to the input image
        detection_model_path: Path to the YOLOv9 model
        conf_threshold: Confidence threshold for detection
        
    Returns:
        image: Original image
        bboxes: List of detected bounding boxes [x1, y1, x2, y2]
    """
    # Load image
    image = cv2.imread(image_path)
    height, width = image.shape[:2]
    
    # Run detection using YOLOv9 (this is a placeholder - you need to integrate with your YOLOv9 implementation)
    # For now, we'll read detection results from a file (assuming the format from your notebook)
    detection_results_file = os.path.join(os.path.dirname(detection_model_path), 'yolov9_pred.txt')
    
    if os.path.exists(detection_results_file):
        with open(detection_results_file, 'r') as f:
            lines = f.readlines()
        
        # Parse detection results
        bboxes = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) >= 6:  # Format: class x1 y1 x2 y2 conf
                _, x1, y1, x2, y2, conf = parts
                x1, y1, x2, y2 = int(float(x1)), int(float(y1)), int(float(x2)), int(float(y2))
                conf = float(conf)
                
                # Filter by confidence
                if conf > conf_threshold:
                    # Calculate aspect ratio to filter out non-digit boxes
                    w = x2 - x1
                    h = y2 - y1
                    ratio = float(h/w)
                    
                    # Filter boxes by aspect ratio (assuming digits have aspect ratio between 1 and 2)
                    if ratio > 1 and ratio < 2:
                        bboxes.append([x1, y1, x2, y2])
    else:
        print(f"Warning: Detection results file {detection_results_file} not found.")
        bboxes = []
    
    return image, bboxes

def process_image(opt):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load models
    if opt.recognition_mode == 'crnn':
        recognition_model, inverse_alphabet_map = load_crnn_model(opt.recognition_model_path, device)
        transform = transforms.Compose([
            transforms.Resize((32, 200)),
            transforms.ToTensor()
        ])
    else:  # resnet
        recognition_model, idx_to_class = load_resnet_model(opt.recognition_model_path, device)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    # Run detection
    image, bboxes = run_detection(opt.image_path, opt.detection_model_path, opt.conf_threshold)
    
    # Sort bounding boxes from left to right
    sorted_bboxes = sorted(bboxes, key=get_center)
    
    # Process each detected box
    results = []
    for i, box in enumerate(sorted_bboxes):
        x1, y1, x2, y2 = box
        cropped_img = image[y1:y2, x1:x2]
        
        # Convert to PIL Image
        cropped_img = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
        
        # Apply transform
        img_tensor = transform(cropped_img).unsqueeze(0).to(device)
        
        # Run recognition
        with torch.no_grad():
            if opt.recognition_mode == 'crnn':
                preds = recognition_model(img_tensor)
                preds = preds.softmax(2)
                text = decode_prediction(preds, inverse_alphabet_map)
            else:  # resnet
                outputs = recognition_model(img_tensor)
                _, preds = torch.max(outputs, 1)
                text = idx_to_class[preds.item()]
        
        results.append(text)
        
        # Draw bounding box on image
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # Combine all results
    final_text = ''.join(results)
    print(f"Recognized text: {final_text}")
    
    # Save or display the result
    if opt.output_path:
        cv2.imwrite(opt.output_path, image)
        print(f"Result saved to {opt.output_path}")
    else:
        # Convert from BGR to RGB for display
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(10, 10))
        plt.imshow(image_rgb)
        plt.title(f"Recognized: {final_text}")
        plt.axis('off')
        plt.show()
    
    return final_text

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True, help='path to input image')
    parser.add_argument('--detection_model_path', type=str, required=True, help='path to YOLOv9 detection model')
    parser.add_argument('--recognition_model_path', type=str, required=True, help='path to recognition model')
    parser.add_argument('--recognition_mode', type=str, choices=['crnn', 'resnet'], default='crnn', 
                        help='recognition model type')
    parser.add_argument('--conf_threshold', type=float, default=0.25, help='confidence threshold for detection')
    parser.add_argument('--output_path', type=str, default='', help='path to save output image')
    
    opt = parser.parse_args()
    process_image(opt) 