# Salt-Pepper Noise Removal Using MGD

A Dual-Phase Approach to Impulse Noise Restoration and Image Quality Detection using Morphological operations and Morphological Gradient Detection (MGD).

## Overview
This project implements a system for removing salt-and-pepper noise from images using morphological operations (Opening and Closing) and classifies the image quality using an SVM classifier trained on features extracted via Morphological Gradient Detection (MGD).

### Key Features
- **Impulse Noise Removal**: Uses a combination of Morphological Opening and Closing to filter out salt-and-pepper noise.
- **MGD-based Feature Extraction**: Extracts unique features from the morphological gradient of the image.
- **Image Classification**: Uses a Support Vector Machine (SVM) to classify images as "Clean" or "Noisy".
- **Interactive GUI**: A modern TkAgg-based interface to process images from MNIST, CIFAR-10, classic IP datasets, or custom user uploads.
- **Real-time Comparison**: Drag-to-reveal comparison between noisy and filtered images.

## Technology Stack
- **Python 3.x**
- **OpenCV**: For morphological operations.
- **PyTorch/Torchvision**: For dataset loading (MNIST, CIFAR-10).
- **Scikit-Learn**: For SVM classification and feature scaling.
- **Matplotlib**: For visualization.
- **Tkinter**: For the graphical user interface.

## Project Structure
- `demo_app.py`: The main interactive GUI application.
- `step1_noise.py` to `step5_demo.py`: Modular steps of the pipeline (Noise addition, filtering, feature extraction, classification, and demo).
- `models/`: Directory containing saved SVM models and scalers.
- `data/`: Directory for datasets (MNIST, CIFAR-10).
- `outputs/`: Directory for saved result previews.

## How to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision opencv-python matplotlib scikit-learn pillow scikit-image
   ```
2. Run the main demo application:
   ```bash
   python demo_app.py
   ```

## Authors
- **Bharat D Nayak** (NNM23IS033)
- **Cadlee Kriston D Souza** (NNM23IS034)
