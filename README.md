# ID Card Text Recognition

This repository contains code for ID card text recognition using a combination of object detection and text recognition models. The pipeline consists of the following components:

1. **Object Detection**: YOLOv9 model for detecting digits in ID cards
2. **Text Recognition**: Multiple approaches including CRNN, ResNet, and Siamese networks

## Project Structure

```
.
├── models/
│   ├── crnn.py             # CRNN model for text recognition
│   ├── resnet.py           # ResNet model for digit classification
│   └── siamese.py          # Siamese network for digit comparison
├── data/
│   └── dataset.py          # Dataset classes and utilities
├── train_crnn.py           # Training script for CRNN model
├── train_resnet.py         # Training script for ResNet model
├── train_siamese.py        # Training script for Siamese network
├── inference_crnn.py       # Inference script for CRNN model
├── inference_resnet.py     # Inference script for ResNet model
├── inference_siamese.py    # Inference script for Siamese network
└── pipeline.py             # Complete detection and recognition pipeline
```

## Installation

1. Clone this repository
2. Install the required dependencies:

```bash
pip install torch torchvision tqdm pillow numpy matplotlib opencv-python
```

## Training Models

### CRNN Model

```bash
python train_crnn.py \
    --train_label_file path/to/train_labels.txt \
    --val_label_file path/to/val_labels.txt \
    --model_dir ./saved_models/crnn \
    --batch_size 32 \
    --lr 0.001 \
    --epochs 100
```

The label file should have the following format:
```
path/to/image1.jpg	123456
path/to/image2.jpg	789012
```

### ResNet Model

```bash
python train_resnet.py \
    --train_dir path/to/train_data \
    --val_dir path/to/val_data \
    --model_dir ./saved_models/resnet \
    --batch_size 32 \
    --lr 0.001 \
    --epochs 50
```

The data directory should have the following structure:
```
train_data/
├── 0/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── 1/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
└── ...
```

### Siamese Network

```bash
python train_siamese.py \
    --train_dir path/to/train_data \
    --val_dir path/to/val_data \
    --model_dir ./saved_models/siamese \
    --batch_size 32 \
    --lr 0.001 \
    --epochs 50
```

## Inference

### CRNN Model

```bash
python inference_crnn.py \
    --model_path ./saved_models/crnn/best_model.pth \
    --input_path path/to/image.jpg \
    --output_file results.txt
```

### ResNet Model

```bash
python inference_resnet.py \
    --model_path ./saved_models/resnet/best_model.pth \
    --input_path path/to/image.jpg \
    --output_file results.txt
```

### Siamese Network

```bash
python inference_siamese.py \
    --model_path ./saved_models/siamese/best_model.pth \
    --reference_dir path/to/reference_images \
    --input_path path/to/image.jpg \
    --output_file results.txt
```

## Complete Pipeline

```bash
python pipeline.py \
    --image_path path/to/id_card.jpg \
    --detection_model_path path/to/yolov9/weights \
    --recognition_model_path ./saved_models/crnn/best_model.pth \
    --recognition_mode crnn \
    --output_path result.jpg
```

## Notes

- The YOLOv9 detection model is not included in this repository. You need to provide your own trained YOLOv9 model.
- For the complete pipeline, you can choose between CRNN and ResNet for the recognition part by setting the `--recognition_mode` parameter.
- The Siamese network is used for comparing digits, which can be useful for verification tasks.

## References

- CRNN: [An End-to-End Trainable Neural Network for Image-based Sequence Recognition and Its Application to Scene Text Recognition](https://arxiv.org/abs/1507.05717)
- ResNet: [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Siamese Network: [Signature Verification using a Siamese Time Delay Neural Network](https://papers.nips.cc/paper/1993/file/288cc0ff022877bd3df94bc9360b9c5d-Paper.pdf)
- YOLOv9: [YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information](https://arxiv.org/abs/2402.13616) 