import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from models.crnn import CRNN
from data.dataset import OCRDataset, encode_text, collate_fn

def train(opt):
    # Define alphabet and mapping
    alphabet = '0123456789'
    alphabet_map = {char: i for i, char in enumerate(alphabet)}
    inverse_alphabet_map = {i: char for i, char in enumerate(alphabet)}
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model directory if it doesn't exist
    os.makedirs(opt.model_dir, exist_ok=True)
    
    # Initialize model
    model = CRNN(imgH=32, nc=3, nclass=len(alphabet_map), nh=256)
    model = model.to(device)
    
    # Define loss function
    criterion = nn.CTCLoss(blank=0, reduction='mean')
    
    # Define optimizer
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    
    # Create datasets
    train_dataset = OCRDataset(opt.train_label_file, alphabet_map)
    val_dataset = OCRDataset(opt.val_label_file, alphabet_map)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=opt.batch_size, 
        shuffle=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=opt.batch_size, 
        shuffle=False,
        collate_fn=collate_fn
    )
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(opt.epochs):
        # Training
        model.train()
        train_loss = 0
        
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{opt.epochs} - Training"):
            images = images.to(device)
            
            # Forward pass
            preds = model(images)
            preds = preds.log_softmax(2)
            
            # Prepare for CTC loss
            batch_size = images.size(0)
            input_lengths = torch.full((batch_size,), preds.size(0), dtype=torch.long)
            
            target_lengths = []
            encoded_targets = []
            
            for target in targets:
                encoded_target = encode_text(target, alphabet_map)
                encoded_targets.append(encoded_target)
                target_lengths.append(len(encoded_target))
            
            target_lengths = torch.IntTensor(target_lengths)
            encoded_targets = torch.cat(encoded_targets)
            
            # Calculate loss
            loss = criterion(preds, encoded_targets, input_lengths, target_lengths)
            
            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0
        
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{opt.epochs} - Validation"):
                images = images.to(device)
                
                # Forward pass
                preds = model(images)
                preds = preds.log_softmax(2)
                
                # Prepare for CTC loss
                batch_size = images.size(0)
                input_lengths = torch.full((batch_size,), preds.size(0), dtype=torch.long)
                
                target_lengths = []
                encoded_targets = []
                
                for target in targets:
                    encoded_target = encode_text(target, alphabet_map)
                    encoded_targets.append(encoded_target)
                    target_lengths.append(len(encoded_target))
                
                target_lengths = torch.IntTensor(target_lengths)
                encoded_targets = torch.cat(encoded_targets)
                
                # Calculate loss
                loss = criterion(preds, encoded_targets, input_lengths, target_lengths)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        # Print epoch results
        print(f"Epoch {epoch+1}/{opt.epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }, os.path.join(opt.model_dir, 'best_model.pth'))
            print(f"Saved best model with validation loss: {best_val_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % opt.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': val_loss,
            }, os.path.join(opt.model_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print("Training completed!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_label_file', type=str, required=True, help='path to training label file')
    parser.add_argument('--val_label_file', type=str, required=True, help='path to validation label file')
    parser.add_argument('--model_dir', type=str, default='./saved_models', help='directory to save models')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='number of epochs')
    parser.add_argument('--save_interval', type=int, default=10, help='save model every n epochs')
    
    opt = parser.parse_args()
    train(opt) 