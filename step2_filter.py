import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import cv2

# ── Load MNIST ───────────────────────────────────────────────
mnist = torchvision.datasets.MNIST(root='./data', train=True,
                                    download=False,
                                    transform=transforms.ToTensor())

# ── Salt & Pepper Noise Function ─────────────────────────────
def add_salt_pepper_noise(image_np, noise_ratio=0.05):  # reduced to 5%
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

# ── Morphological Filter Function ────────────────────────────
def morphological_filter(noisy_image):
    img_uint8 = (noisy_image * 255).astype(np.uint8)

    # Cross-shaped kernel (gentler than square on thin strokes)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))

    # Closing first = fills pepper (black) noise holes
    closed = cv2.morphologyEx(img_uint8, cv2.MORPH_CLOSE, kernel)

    # Opening after = removes salt (white) noise dots
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

    return opened.astype(np.float32) / 255.0

# ── Test on 5 images ──────────────────────────────────────────
fig, axes = plt.subplots(5, 3, figsize=(9, 14))
axes[0, 0].set_title('Clean',    fontsize=13)
axes[0, 1].set_title('Noisy',    fontsize=13)
axes[0, 2].set_title('Filtered', fontsize=13)

for i in range(5):
    img, label = mnist[i]
    img_np   = img.numpy().squeeze()
    noisy    = add_salt_pepper_noise(img_np)
    filtered = morphological_filter(noisy)

    axes[i, 0].imshow(img_np,   cmap='gray')
    axes[i, 1].imshow(noisy,    cmap='gray')
    axes[i, 2].imshow(filtered, cmap='gray')
    axes[i, 0].set_ylabel(f'label={label}', fontsize=10)

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig('outputs/step2_filtered_preview.png')
print("Saved → outputs/step2_filtered_preview.png")
plt.show()
print("Step 2 DONE!")
