import os
import torch
import numpy as np
import cv2
from PIL import Image

from models import ImprovedDeepfakeDataset


class TextMaskedDeepfakeDataset(ImprovedDeepfakeDataset):
    def __init__(self, *args, mask_text=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.mask_text = mask_text

    def _mask_text_regions(self, pil_image):
        # Detect and inpaint text-like overlays inside tight top/bottom bands.
        # Using Canny edges rather than brightness so we don't catch skin/sky/clothes.
        rgb = np.array(pil_image)
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        # Only look in the top 8% and bottom 15% where overlays typically sit
        top_band = int(0.08 * h)
        bottom_band = int(0.85 * h)
        band_mask = np.zeros((h, w), dtype=np.uint8)
        band_mask[:top_band, :] = 255
        band_mask[bottom_band:, :] = 255

        edges = cv2.Canny(gray, 100, 200)
        edges = cv2.bitwise_and(edges, band_mask)

        # Merge nearby horizontal edges into text-strip candidates
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        text_strips = cv2.dilate(edges, kernel, iterations=2)
        text_strips = cv2.morphologyEx(text_strips, cv2.MORPH_CLOSE, kernel)

        # Keep only wide, low aspect ratio strips
        clean = np.zeros_like(text_strips)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(text_strips)
        for i in range(1, n_labels):
            x, y, comp_w, comp_h, area = stats[i]
            aspect = comp_w / max(1, comp_h)
            if aspect >= 2.0 and comp_w >= 0.15 * w and area >= 200:
                clean[labels == i] = 255

        if not clean.any():
            return pil_image

        final_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        clean = cv2.dilate(clean, final_kernel, iterations=1)

        inpainted = cv2.inpaint(bgr, clean, 3, cv2.INPAINT_TELEA)
        inpainted_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        return Image.fromarray(inpainted_rgb)

    def __getitem__(self, idx):
        try:
            real_idx = self.valid_files[idx]
            img_name = self.metadata.iloc[real_idx]["Filename"]
            img_path = os.path.join(self.image_dir, img_name)

            with Image.open(img_path) as img:
                image = img.convert("RGB")

            if self.mask_text:
                image = self._mask_text_regions(image)

            if self.train:
                image = self.train_transform(image)

            inputs = self.processor(images=image, return_tensors="pt")
            label = 1 if self.metadata.iloc[real_idx]["Ground Truth"].lower() == "fake" else 0
            return inputs["pixel_values"][0], label

        except Exception as e:
            print(f"Error loading {img_name if 'img_name' in locals() else 'unknown'}: {e}")
            dummy = torch.zeros((3, 224, 224))
            label = 1 if self.metadata.iloc[real_idx]["Ground Truth"].lower() == "fake" else 0
            return dummy, label
