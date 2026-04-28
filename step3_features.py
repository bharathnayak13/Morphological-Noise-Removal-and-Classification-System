import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import cv2

# ── Load MNIST ───────────────────────────────────────────────
mnist = torchvision.datasets.MNIST(root='./data', train=True,
                                    download=False,
                                    transform=transforms.ToTensor())

# ── Noise Function ────────────────────────────────────────────
def add_salt_pepper_noise(image_np, noise_ratio=0.05):
    noisy = image_np.copy()
    total_pixels = image_np.size
    num_noisy = int(noise_ratio * total_pixels)

    coords = [np.random.randint(0, i, num_noisy // 2)
              for i in image_np.shape]
    noisy[tuple(coords)] = 1.0

    coords = [np.random.randint(0, i, num_noisy // 2)
              for i in image_np.shape]
    noisy[tuple(coords)] = 0.0

    return noisy

# ── Morphological Filter ──────────────────────────────────────
def morphological_filter(noisy_image):
    img_uint8 = (noisy_image * 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    closed = cv2.morphologyEx(img_uint8, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(closed,    cv2.MORPH_OPEN,  kernel)
    return opened.astype(np.float32) / 255.0

# ── MGD Feature Extraction ────────────────────────────────────
def extract_mgd_features(image_np):
    img_uint8 = (image_np * 255).astype(np.uint8)
    kernel    = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    # MGD = Dilation - Erosion
    dilated  = cv2.dilate(img_uint8, kernel)
    eroded   = cv2.erode( img_uint8, kernel)
    gradient = cv2.subtract(dilated, eroded)

    # Feature 1: Mean of gradient (overall edge intensity)
    mean_grad = np.mean(gradient)

    # Feature 2: Variance of image (spread of pixel values)
    variance  = np.var(image_np)

    # Feature 3: Edge density (% of pixels with high gradient)
    edge_density = np.sum(gradient > 30) / gradient.size

    # Feature 4: Max gradient value
    max_grad  = np.max(gradient)

    return np.array([mean_grad, variance, edge_density, max_grad])

# ── Build Dataset: 500 clean + 500 noisy ─────────────────────
print("Extracting features from 1000 images...")
features = []
labels   = []   # 0 = clean, 1 = noisy

for i in range(500):
    img, _ = mnist[i]
    img_np = img.numpy().squeeze()

    # Clean image features → label 0
    features.append(extract_mgd_features(img_np))
    labels.append(0)

    # Noisy image features → label 1
    noisy = add_salt_pepper_noise(img_np)
    features.append(extract_mgd_features(noisy))
    labels.append(1)

features = np.array(features)
labels   = np.array(labels)

# ── Save for next step ────────────────────────────────────────
np.save('data/features.npy', features)
np.save('data/labels.npy',   labels)

print(f"Features shape : {features.shape}")
print(f"Labels shape   : {labels.shape}")
print(f"Sample clean   : {features[0]}")
print(f"Sample noisy   : {features[1]}")
print("Step 3 DONE!")
