# Basic Image Processing Techniques

A small Python + OpenCV project demonstrating core image processing operations, alongside an interactive browser-based convolution visualizer.

## What's included

### `image_processing.py`
Applies and compares several classic image processing techniques on a sample image:

- Brightness and contrast adjustment
- Histogram equalization
- Gaussian blur
- Salt-and-pepper noise simulation + median filtering (denoising)
- Sharpening via convolution kernel
- Edge detection using a **manually implemented convolution function** (written from scratch with NumPy, not `cv2.filter2D`, to show how convolution works at the pixel level)

Results are displayed side-by-side using Matplotlib.

### `convolution_visualizer.html`
An interactive browser tool that visualizes how convolution works pixel-by-pixel on a real image (the classic "cameraman" test image): pick a kernel (edge detection, blur, sharpen, etc.), and watch the sliding window and resulting output update live on an HTML5 canvas.

### `Basic_Image_Processing_Slides.pptx`
Presentation slides accompanying the project (group project).

### `results.png` / `sample_input.jpg`
Sample input and output comparison images.

## Tech

- Python, OpenCV (`cv2`), NumPy, Matplotlib
- Vanilla JavaScript + HTML5 Canvas for the interactive visualizer

## Run it

```bash
pip install opencv-python numpy matplotlib
python image_processing.py
```

For the visualizer, just open `convolution_visualizer.html` in a browser.

## Context

Originally built as a university coursework project (joint presentation with a teammate); the code and interactive visualizer were written individually.
