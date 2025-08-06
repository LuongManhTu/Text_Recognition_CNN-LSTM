import os
import argparse
import torch
from PIL import Image
import numpy as np
from torchvision import transforms
from tqdm import tqdm

from models.siamese import SiameseNetwork

def inference(opt):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    checkpoint = torch.load(opt.model_path, map_location=device)
    model = SiameseNetwork()
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Define image transform
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])
    
    # Load reference images
    reference_images = {}
    for class_name in os.listdir(opt.reference_dir):
        class_dir = os.path.join(opt.reference_dir, class_name)
        if os.path.isdir(class_dir):
            image_paths = [os.path.join(class_dir, f) for f in os.listdir(class_dir) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            if image_paths:
                # Use the first image as reference for this class
                img_path = image_paths[0]
                img = Image.open(img_path).convert('L')  # Convert to grayscale
                img_tensor = transform(img).unsqueeze(0).to(device)
                reference_images[class_name] = img_tensor
    
    # Process test images
    if os.path.isfile(opt.input_path):
        file_paths = [opt.input_path]
    else:
        file_paths = [os.path.join(opt.input_path, f) for f in os.listdir(opt.input_path) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    results = []
    
    for img_path in tqdm(file_paths, desc="Processing images"):
        # Load and preprocess image
        img = Image.open(img_path).convert('L')
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Compare with all reference images
        min_distance = float('inf')
        best_match = None
        
        for class_name, ref_tensor in reference_images.items():
            with torch.no_grad():
                distance = model(img_tensor, ref_tensor).item()
            
            if distance < min_distance:
                min_distance = distance
                best_match = class_name
        
        results.append((os.path.basename(img_path), best_match, min_distance))
        print(f"File: {os.path.basename(img_path)}, Prediction: {best_match}, Distance: {min_distance:.4f}")
    
    # Save results to file if specified
    if opt.output_file:
        with open(opt.output_file, 'w') as f:
            for img_name, prediction, distance in results:
                f.write(f"{img_name}\t{prediction}\t{distance:.4f}\n")
        print(f"Results saved to {opt.output_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='path to trained model')
    parser.add_argument('--reference_dir', type=str, required=True, help='directory with reference images')
    parser.add_argument('--input_path', type=str, required=True, help='path to input image or directory')
    parser.add_argument('--output_file', type=str, default='', help='path to output file for results')
    
    opt = parser.parse_args()
    inference(opt) 