import torch
import torch.nn as nn
import torchvision.models as models

def create_resnet_model(num_classes, pretrained=True):
    """
    Create a ResNet model for classification
    
    Args:
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        
    Returns:
        model: ResNet model
    """
    # Load pretrained ResNet model
    model = models.resnet18(pretrained=pretrained)
    
    # Modify the final layer for our classification task
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    
    return model 