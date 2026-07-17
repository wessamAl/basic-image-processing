import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'


img     = cv2.imread("images.jpg")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray    = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

bright = cv2.convertScaleAbs(img_rgb, alpha=1.0, beta=60)

contrast = cv2.convertScaleAbs(img_rgb, alpha=2.0, beta=0)

equalized = cv2.equalizeHist(gray)

blur = cv2.GaussianBlur(gray, (21, 21), sigmaX=5)

noisy = gray.copy()
noise_mask = np.random.random(gray.shape) < 0.05
noisy[noise_mask] = 255
median = cv2.medianBlur(noisy, 5)

sharpen_kernel = np.array([[ 0, -1,  0],
                            [-1,  5, -1],
                            [ 0, -1,  0]])
sharpened = cv2.filter2D(img_rgb, -1, sharpen_kernel)

def manual_convolution(image, kernel):
    kh, kw = kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect')
    output = np.zeros_like(image, dtype=np.float32)

    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            region = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(region * kernel)

    return np.clip(output, 0, 255).astype(np.uint8)
edge_kernel = np.array([[-1, -1, -1],
                         [-1,  8, -1],
                         [-1, -1, -1]], dtype=np.float32)
manual_result = manual_convolution(gray, edge_kernel)


titles = [
    ("Original",          img_rgb,       ""),
    ("Brightness +60",    bright,        ""),
    ("Contrast x2",       contrast,      ""),
    ("Histogram EQ",      equalized,     "gray"),
    ("Gaussian Blur",     blur,          "gray"),
    ("Median (denoised)", median,        "gray"),
    ("Sharpened",         sharpened,     ""),
    ("Edge Detection",    manual_result, "gray"),
]

fig, axes = plt.subplots(2, 4, figsize=(18, 9))
fig.suptitle("Basic Image Processing Techniques", fontsize=18, fontweight='bold', y=1.01)

for ax, (title, image, cmap) in zip(axes.flat, titles):
    if len(image.shape) == 3:
        ax.imshow(image)
    else:
        ax.imshow(image, cmap='gray')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    ax.axis('off')

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches='tight')
plt.show()
print("Done! saved as results.png")