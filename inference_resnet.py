import os
import argparse
import torch
from PIL import Image
import numpy as np
from torchvision import transforms

from models.resnet import create_resnet_model

def inference(opt):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint = torch.load(opt.model_path, map_location=device)
    class_to_idx = checkpoint['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Initialize model
    num_classes = len(class_to_idx)
    model = create_resnet_model(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Define image transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Process single image or directory
    if os.path.isfile(opt.input_path):
        file_paths = [opt.input_path]
    else:
        file_paths = [os.path.join(opt.input_path, f) for f in os.listdir(opt.input_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    results = []
    
    for img_path in file_paths:
        # Load and preprocess image
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Forward pass
        with torch.no_grad():
            outputs = model(img_tensor)
            _, preds = torch.max(outputs, 1)
            prediction = idx_to_class[preds.item()]
        
        results.append((os.path.basename(img_path), prediction))
        print(f"File: {os.path.basename(img_path)}, Prediction: {prediction}")
    
    # Save results to file if specified
    if opt.output_file:
        with open(opt.output_file, 'w') as f:
            for img_name, prediction in results:
                f.write(f"{img_name}\t{prediction}\n")
        print(f"Results saved to {opt.output_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='path to trained model')
    parser.add_argument('--input_path', type=str, required=True, help='path to input image or directory')
    parser.add_argument('--output_file', type=str, default='', help='path to output file for results')
    
    opt = parser.parse_args()
    inference(opt) 