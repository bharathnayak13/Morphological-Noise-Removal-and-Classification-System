import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt

# ── Load MNIST ──────────────────────────────────────────────
print("Loading MNIST...")
mnist = torchvision.datasets.MNIST(root='./data', train=True,
                                    download=True,
                                    transform=transforms.ToTensor())
print(f"MNIST loaded! Total images: {len(mnist)}")

# ── Salt & Pepper Noise Function ─────────────────────────────
def add_salt_pepper_noise(image_np, noise_ratio=0.1):
    noisy = image_np.copy()
    total_pixels = image_np.size
    num_noisy = int(noise_ratio * total_pixels)

    # Salt (white pixels)
    coords = [np.random.randint(0, i, num_noisy // 2)
              for i in image_np.shape]
    noisy[tuple(coords)] = 1.0

    # Pepper (black pixels)
    coords = [np.random.randint(0, i, num_noisy // 2)
              for i in image_np.shape]
    noisy[tuple(coords)] = 0.0

    return noisy

# ── Test on 5 MNIST images ────────────────────────────────────
fig, axes = plt.subplots(5, 2, figsize=(6, 14))

for i in range(5):
    img, label = mnist[i]
    img_np  = img.numpy().squeeze()
    noisy   = add_salt_pepper_noise(img_np)

    axes[i, 0].imshow(img_np, cmap='gray')
    axes[i, 0].set_title(f'Clean  (label={label})')
    axes[i, 1].imshow(noisy,  cmap='gray')
    axes[i, 1].set_title(f'Noisy  (label={label})')

for ax in axes.flat:
    ax.axis('off')

plt.tight_layout()
plt.savefig('outputs/step1_noise_preview.png')
print("Saved → outputs/step1_noise_preview.png")
plt.show()
print("Step 1 DONE!")
