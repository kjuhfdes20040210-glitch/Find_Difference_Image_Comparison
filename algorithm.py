import numpy as np
import cv2

def _load_as_bgr(path): #normalize any image to BGR for comparison

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if img is None:
        raise FileNotFoundError(path)
    
    if img.dtype != np.uint8:                     # convert to 8-bit
        img = cv2.convertScaleAbs(img, alpha=255.0 / img.max())

    if img.ndim == 2:                             # grayscale has (H,W), espand to (H,W,3)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    if img.shape[2] == 4:                   

        alpha = img[:, :, 3:4].astype(np.float32) / 255.0 # normalize alpha channel to [0,1]
        bgr   = img[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)

        print(f"Image has alpha = {alpha}, bgr = {bgr}, white = {white}")
        print("\n")

        return (bgr * alpha + white * (1 - alpha)).astype(np.uint8)
    
    return img                                    

def compare_images(img1_path, img2_path, output_path="diff_output.png",
                   pixel_threshold=25, min_pixels= 80, pad=10, debug_mask_path=None):

    """
    min_pixels describe the candidate region to be circled.
    pad adds a margin to the circle radius for clear visualization.
    """
    a = _load_as_bgr(img1_path)
    b = _load_as_bgr(img2_path)

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    
    diff = cv2.absdiff(a, b).max(axis=2) # A pixel is flagged for siginificant difference if any of its channels differ by more than pixel_threshold
    mask = (diff > pixel_threshold).astype(np.uint8) * 255

    #print(mask)
    #print("\n")

    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) #masking the noise

    if not mask.any():
        print("Images are identical")
        return True

    if debug_mask_path:
        cv2.imwrite(debug_mask_path, mask)  

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    print(labels)
    #print("\n")

    out = b.copy()
    drawn = 0

    for i in range(1, n):                          # label 0 (background)
        x, y, w, h, area = stats[i]

        if area < min_pixels:                     
            continue

        cx, cy = int(x + w / 2), int(y + h / 2)
        r = int(max(w, h) / 2) + pad
        cv2.circle(out, (cx, cy), r, (0, 0, 255), 2) # thickness 2 pixels.
        drawn += 1

    cv2.imwrite(output_path, out) #png gives lossless output
    print(f"{drawn} differing region(s) → {output_path}")
    return False