import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import numpy as np

class OCRDataset(Dataset):
    def __init__(self, label_file, alphabet_map, transform=None):
        """Inits dataset"""
        self.label_file = label_file
        self.alphabet_map = alphabet_map
        with open(label_file, 'r') as label_f:
            lines = label_f.readlines()

        img_paths = []
        img_labels = []
        for line in lines:
            line = line.strip("\n")
            img_path, img_label = line.split("\t")
            img_paths.append(img_path)
            img_labels.append(img_label.strip())

        self.img_paths = img_paths
        self.labels = img_labels
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((32, 200)),
                transforms.ToTensor()
            ])
        else:
            self.transform = transform
        
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        img = Image.open(img_path)
        img = img.convert('RGB')
        img = self.transform(img)
        label = self.labels[idx]
        return img, label
        
    def __len__(self):
        return len(self.labels)


def encode_text(text, alphabet_map):
    """Encode text labels to tensor for CTC loss"""
    text_encoded = []
    for char in text:
        if char in alphabet_map:
            text_encoded.append(alphabet_map[char])
    return torch.IntTensor(text_encoded)


def decode_prediction(pred, alphabet):
    """Decode model prediction to text"""
    pred = pred.cpu().detach().numpy()
    t = pred.argmax(axis=2)
    
    char_list = []
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            if t[i, j] != 0 and (not (i > 0 and t[i - 1, j] == t[i, j])):
                char_list.append(alphabet[t[i, j]])
    
    return ''.join(char_list)


def collate_fn(batch):
    """Collate function for DataLoader"""
    images, labels = zip(*batch)
    images = torch.stack(images, 0)
    return images, labels 