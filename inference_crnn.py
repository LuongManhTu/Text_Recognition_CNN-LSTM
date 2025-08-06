import os
import argparse
import torch
from PIL import Image
import numpy as np
from torchvision import transforms

from models.crnn import CRNN
from data.dataset import decode_prediction

def inference(opt):
    # Define alphabet and mapping
    alphabet = '0123456789'
    alphabet_map = {char: i for i, char in enumerate(alphabet)}
    inverse_alphabet_map = {i: char for i, char in enumerate(alphabet)}
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize model
    model = CRNN(imgH=32, nc=3, nclass=len(alphabet_map), nh=256)
    
    # Load model weights
    checkpoint = torch.load(opt.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Define image transform
    transform = transforms.Compose([
        transforms.Resize((32, 200)),
        transforms.ToTensor()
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
        img = transform(img).unsqueeze(0).to(device)
        
        # Forward pass
        with torch.no_grad():
            preds = model(img)
            preds = preds.softmax(2)
        
        # Decode prediction
        text = decode_prediction(preds, inverse_alphabet_map)
        
        results.append((os.path.basename(img_path), text))
        print(f"File: {os.path.basename(img_path)}, Prediction: {text}")
    
    # Save results to file if specified
    if opt.output_file:
        with open(opt.output_file, 'w') as f:
            for img_name, text in results:
                f.write(f"{img_name}\t{text}\n")
        print(f"Results saved to {opt.output_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='path to trained model')
    parser.add_argument('--input_path', type=str, required=True, help='path to input image or directory')
    parser.add_argument('--output_file', type=str, default='', help='path to output file for results')
    
    opt = parser.parse_args()
    inference(opt) 