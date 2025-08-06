import torch
import torch.nn as nn
import torch.nn.functional as F

class SiameseTwin(nn.Module):
    def __init__(self):
        super(SiameseTwin, self).__init__()
        
        self.conv1 = nn.Conv2d(1, 128, kernel_size=2, stride=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(0.4)
        
        self.conv2 = nn.Conv2d(128, 128, kernel_size=2, stride=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(0.4)
        
        self.conv3 = nn.Conv2d(128, 64, kernel_size=2, stride=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(0.4)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, 128)
        
    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        x = self.conv3(x)
        x = F.relu(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x

class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.twin = SiameseTwin()
        
    def forward(self, input1, input2):
        # Get embeddings for both inputs
        output1 = self.twin(input1)
        output2 = self.twin(input2)
        
        # Calculate cosine similarity
        return self.cosine_similarity(output1, output2)
    
    def cosine_similarity(self, x1, x2):
        # Compute cosine similarity between the two vectors
        dot_product = torch.sum(x1 * x2, dim=1)
        norm_x1 = torch.sqrt(torch.sum(torch.square(x1), dim=1))
        norm_x2 = torch.sqrt(torch.sum(torch.square(x2), dim=1))
        
        # Return distance (1 - similarity) for contrastive loss
        return 1 - dot_product / (norm_x1 * norm_x2 + 1e-7)
    
    def get_embedding(self, x):
        # Get embedding for a single input
        return self.twin(x) 