import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
import random

from models.siamese import SiameseNetwork

class SiameseDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        # Get all class folders
        self.classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
        
        # Get all image paths by class
        self.class_images = {}
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            self.class_images[class_name] = [
                os.path.join(class_dir, img_name) 
                for img_name in os.listdir(class_dir) 
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
    
    def __len__(self):
        # Return a large number to ensure enough pairs during training
        return 10000
    
    def __getitem__(self, idx):
        # Randomly choose whether to create a genuine or impostor pair
        is_genuine = random.random() > 0.5
        
        if is_genuine:
            # Genuine pair: same class
            class_name = random.choice(self.classes)
            if len(self.class_images[class_name]) < 2:
                # If not enough images in this class, try another one
                while len(self.class_images[class_name]) < 2:
                    class_name = random.choice(self.classes)
            
            img1_path, img2_path = random.sample(self.class_images[class_name], 2)
            label = 1  # Same class
        else:
            # Impostor pair: different classes
            class1, class2 = random.sample(self.classes, 2)
            img1_path = random.choice(self.class_images[class1])
            img2_path = random.choice(self.class_images[class2])
            label = 0  # Different classes
        
        # Load and transform images
        img1 = Image.open(img1_path).convert('L')  # Convert to grayscale
        img2 = Image.open(img2_path).convert('L')
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        return img1, img2, torch.FloatTensor([label])

def train(opt):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model directory if it doesn't exist
    os.makedirs(opt.model_dir, exist_ok=True)
    
    # Define transforms
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])
    
    # Create datasets
    train_dataset = SiameseDataset(opt.train_dir, transform=transform)
    val_dataset = SiameseDataset(opt.val_dir, transform=transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=opt.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=opt.batch_size, shuffle=False, num_workers=4)
    
    # Initialize model
    model = SiameseNetwork()
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    
    # Training loop
    best_val_loss = float('inf')
    for epoch in range(opt.epochs):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for img1, img2, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{opt.epochs} - Training"):
            img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            distances = model(img1, img2)
            
            # Convert distances to predictions (0 if distance > 0.5, 1 if distance <= 0.5)
            predictions = (distances <= 0.5).float()
            
            # Calculate loss
            loss = criterion(1 - distances, labels)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item() * img1.size(0)
            train_correct += torch.sum(predictions == labels)
            train_total += labels.size(0)
        
        train_loss = train_loss / train_total
        train_acc = train_correct.float() / train_total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for img1, img2, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{opt.epochs} - Validation"):
                img1, img2, labels = img1.to(device), img2.to(device), labels.to(device)
                
                # Forward pass
                distances = model(img1, img2)
                
                # Convert distances to predictions
                predictions = (distances <= 0.5).float()
                
                # Calculate loss
                loss = criterion(1 - distances, labels)
                
                # Statistics
                val_loss += loss.item() * img1.size(0)
                val_correct += torch.sum(predictions == labels)
                val_total += labels.size(0)
        
        val_loss = val_loss / val_total
        val_acc = val_correct.float() / val_total
        
        # Print epoch results
        print(f"Epoch {epoch+1}/{opt.epochs}, "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(opt.model_dir, 'best_model.pth'))
            print(f"Saved best model with validation loss: {best_val_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % opt.save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
            }, os.path.join(opt.model_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    print("Training completed!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_dir', type=str, required=True, help='directory with training data')
    parser.add_argument('--val_dir', type=str, required=True, help='directory with validation data')
    parser.add_argument('--model_dir', type=str, default='./saved_models', help='directory to save models')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
    parser.add_argument('--save_interval', type=int, default=5, help='save model every n epochs')
    
    opt = parser.parse_args()
    train(opt) 