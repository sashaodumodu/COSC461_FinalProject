import glob
import os
import random
import cv2
import numpy as np

random.seed(42)

src_img_dir = "/home/sasha/datasets/VOC/images/test2007"
src_lbl_dir = "/home/sasha/datasets/VOC/labels/test2007"
base_out = "/home/sasha/datasets/VOC_perturb"

modes = ["pixelate", "blur", "crop", "contrast"]
for m in modes:
    os.makedirs(f"{base_out}/{m}/images/test2007", exist_ok=True)
    os.makedirs(f"{base_out}/{m}/labels/test2007", exist_ok=True)

    # Create a dedicated YAML for each experiment
    yaml_content = f"""path: {base_out}/{m}
train: images/test2007
val: images/test2007

names:
  0: aeroplane
  1: bicycle
  2: bird
  3: boat
  4: bottle
  5: bus
  6: car
  7: cat
  8: chair
  9: cow
  10: diningtable
  11: dog
  12: horse
  13: motorbike
  14: person
  15: pottedplant
  16: sheep
  17: sofa
  18: train
  19: tvmonitor
"""
    with open(f"voc_{m}.yaml", "w") as yf:
        yf.write(yaml_content)

# Symlink unchanged labels for pixelate, blur, and contrast
for m in ["pixelate", "blur", "contrast"]:
    for lbl_path in glob.glob(f"{src_lbl_dir}/*.txt"):
        dst = f"{base_out}/{m}/labels/test2007/{os.path.basename(lbl_path)}"
        if not os.path.exists(dst):
            os.symlink(lbl_path, dst)

print("Generating perturbed test2007 images and adjusting crop bounding boxes...")

for img_path in sorted(glob.glob(f"{src_img_dir}/*.jpg")):
    fname = os.path.basename(img_path)
    stem = os.path.splitext(fname)[0]
    lbl_path = f"{src_lbl_dir}/{stem}.txt"

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # 1. Pixelation (downsample 4x -> nearest-neighbor upsample)
    small = cv2.resize(img, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_LINEAR)
    pix = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"{base_out}/pixelate/images/test2007/{fname}", pix)

    # 2. Gaussian Blur (9x9 kernel)
    blur = cv2.GaussianBlur(img, (9, 9), 0)
    cv2.imwrite(f"{base_out}/blur/images/test2007/{fname}", blur)

    # 3. Color Contrast (reduce contrast alpha=0.5, brighten beta=20)
    contrast = cv2.convertScaleAbs(img, alpha=0.5, beta=20)
    cv2.imwrite(f"{base_out}/contrast/images/test2007/{fname}", contrast)

    # 4. Random Cropping (crop 80% of width & height at random offset, then adjust YOLO labels)
    crop_w, crop_h = int(w * 0.8), int(h * 0.8)
    x0 = random.randint(0, w - crop_w)
    y0 = random.randint(0, h - crop_h)
    x1, y1 = x0 + crop_w, y0 + crop_h

    cropped_img = img[y0:y1, x0:x1]
    cv2.imwrite(f"{base_out}/crop/images/test2007/{fname}", cropped_img)

    # Recompute normalized bounding boxes inside the cropped window
    new_lines = []
    if os.path.exists(lbl_path):
        with open(lbl_path) as lf:
            for line in lf:
                parts = line.strip().split()
                cls_id = parts[0]
                xc, yc, bw, bh = map(float, parts[1:5])

                # Convert normalized -> pixel coords
                bx1 = (xc - bw / 2) * w
                by1 = (yc - bh / 2) * h
                bx2 = (xc + bw / 2) * w
                by2 = (yc + bh / 2) * h

                # Clip box to crop boundaries
                nx1 = max(bx1, x0) - x0
                ny1 = max(by1, y0) - y0
                nx2 = min(bx2, x1) - x0
                ny2 = min(by2, y1) - y0

                # Keep box if at least 25% of original box remains visible
                orig_area = max(1e-6, (bx2 - bx1) * (by2 - by1))
                new_area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
                if new_area / orig_area >= 0.25:
                    nxc = ((nx1 + nx2) / 2) / crop_w
                    nyc = ((ny1 + ny2) / 2) / crop_h
                    nbw = (nx2 - nx1) / crop_w
                    nbh = (ny2 - ny1) / crop_h
                    new_lines.append(f"{cls_id} {nxc:.6f} {nyc:.6f} {nbw:.6f} {nbh:.6f}\n")

    with open(f"{base_out}/crop/labels/test2007/{stem}.txt", "w") as out_lf:
        out_lf.writelines(new_lines)

print("All 4 experiments and YAML files created successfully!")

