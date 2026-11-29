"""Debug script: 90-degree rotated OCR for vertical text and tiled bottom-third storefront scan."""

import re
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import easyocr

DEBUG_DIR = Path("data/holdout/debug")
STOREFRONT_DIR = DEBUG_DIR / "storefront_tiles"
VERTICAL_DIR = DEBUG_DIR / "vertical_crops"
STOREFRONT_DIR.mkdir(parents=True, exist_ok=True)
VERTICAL_DIR.mkdir(parents=True, exist_ok=True)

reader_ja = easyocr.Reader(["en", "ja"], gpu=False, verbose=False)
reader_en = easyocr.Reader(["en"], gpu=False, verbose=False)

def test_vertical_ocr(image_path: Path):
    """Test 90-degree rotated crops for detecting vertical Japanese / Asian text."""
    print(f"\n--- Testing Vertical OCR on {image_path.name} ---")
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    
    # Check full image at 0, 90, 270 degrees
    rotations = [(0, "0deg"), (90, "90deg_cw"), (270, "270deg_ccw")]
    tokens_by_rot = {}
    
    for angle, label in rotations:
        rot_img = img.rotate(angle, expand=True)
        arr = np.array(rot_img)
        res = reader_ja.readtext(arr, text_threshold=0.20, low_text=0.20)
        found = []
        for bbox, text, conf in res:
            clean = str(text).strip()
            if len(clean) >= 2 and float(conf) >= 0.30:
                found.append({"text": clean, "confidence": round(float(conf), 3), "bbox": bbox})
        tokens_by_rot[label] = found
        print(f"Angle {label}: found {len(found)} tokens: {[t['text'] for t in found]}")
        
        # Save annotated image for this angle
        annotated = arr.copy()
        for t in found:
            pts = np.array(t["bbox"], dtype=np.int32)
            cv2.polylines(annotated, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
            cv2.putText(annotated, f"{t['text']} ({t['confidence']:.2f})", (int(pts[0][0]), max(15, int(pts[0][1]) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        Image.fromarray(annotated).save(VERTICAL_DIR / f"{image_path.stem}_{label}.jpg")

    return tokens_by_rot

def test_storefront_tiling(image_path: Path):
    """Tile bottom third of the image at 2x and 3x upscale to read lower storefront signage."""
    print(f"\n--- Testing Storefront Tiling on {image_path.name} ---")
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    
    # Bottom third
    y_start = int(h * 0.60)
    bottom_third = img.crop((0, y_start, w, h))
    bw, bh = bottom_third.size
    
    # Tiles: 4 overlapping horizontal tiles covering the storefront facade
    tile_w = int(bw * 0.40)
    step = int(bw * 0.20)
    
    found_tokens = []
    
    tile_idx = 0
    for x in range(0, bw - step, step):
        x_end = min(bw, x + tile_w)
        crop = bottom_third.crop((x, 0, x_end, bh))
        crop_arr = np.array(crop)
        
        for scale in [2, 3]:
            scaled = cv2.resize(crop_arr, (crop_arr.shape[1] * scale, crop_arr.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
            
            # 1. Standard RGB
            res1 = reader_en.readtext(scaled, text_threshold=0.10, low_text=0.10)
            
            # 2. CLAHE contrast enhanced
            gray = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            res2 = reader_en.readtext(enhanced, text_threshold=0.08, low_text=0.08)
            
            for res in [res1, res2]:
                for bbox, text, conf in res:
                    clean = str(text).strip()
                    clean_alpha = re.sub(r"[^a-zA-Z0-9]+", "", clean)
                    if len(clean_alpha) >= 3 and float(conf) >= 0.20:
                        entry = {
                            "text": clean,
                            "clean": clean_alpha,
                            "confidence": round(float(conf), 3),
                            "scale": scale,
                            "tile_idx": tile_idx,
                            "box_in_crop": bbox,
                        }
                        if not any(f["clean"].lower() == clean_alpha.lower() for f in found_tokens):
                            found_tokens.append(entry)
                            print(f"Storefront token found: '{clean}' (conf: {conf:.3f}, scale: {scale}x, tile: {tile_idx})")
        
        # Save tile image
        crop.save(STOREFRONT_DIR / f"tile_{tile_idx}.png")
        tile_idx += 1

    return found_tokens

if __name__ == "__main__":
    tokyo_path = Path("data/holdout/tokyo_plane.jpeg")
    nysc_path = Path("data/holdout/nysc_manhattan.jpeg")
    
    if tokyo_path.exists():
        test_vertical_ocr(tokyo_path)
    if nysc_path.exists():
        test_vertical_ocr(nysc_path)
        test_storefront_tiling(nysc_path)
