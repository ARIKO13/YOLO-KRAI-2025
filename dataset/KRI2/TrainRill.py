import cv2
import numpy as np
import os
import random
from glob import glob

# ==========================================
# CONFIG
# ==========================================
IMG_SIZE = 640                
TARGET_IMAGES = 1000          
CLASS_ID = 1                 

SYMBOLS_DIR = r"D:\Testing Abuboy\dataset_baru_fix\rotate_doang\real"        
BACKGROUNDS_DIR = r"D:\Testing Abuboy\backgrounds" 
OUTPUT_DIR = "HASIL_DATASET_RILL"              

train_img_dir = f"{OUTPUT_DIR}/images/train"
train_lab_dir = f"{OUTPUT_DIR}/labels/train"
os.makedirs(train_img_dir, exist_ok=True)
os.makedirs(train_lab_dir, exist_ok=True)

symbol_paths = glob(os.path.join(SYMBOLS_DIR, "*.png")) + glob(os.path.join(SYMBOLS_DIR, "*.jpg"))
bg_paths = glob(os.path.join(BACKGROUNDS_DIR, "*.*"))

if not symbol_paths or not bg_paths:
    print("❌ Folder kosong!")
    exit()

# ==========================================
# 1. KARDUS REALISTIS
# ==========================================
def jadikan_kardus_realistis(img_bgr):
    h, w = img_bgr.shape[:2]
    
    noise = np.random.normal(0, 5, (h, w, 3)).astype(np.int16)
    box = np.clip(img_bgr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    gradient = np.linspace(random.uniform(0.6, 0.9), random.uniform(1.0, 1.2), w)
    if random.choice([True, False]):
        gradient = gradient[::-1]

    gradient_2d = np.tile(gradient, (h, 1))
    gradient_3d = np.dstack([gradient_2d]*3)
    box = np.clip(box * gradient_3d, 0, 255).astype(np.uint8)

    return cv2.cvtColor(box, cv2.COLOR_BGR2BGRA)

# ==========================================
# 2. ROTATE
# ==========================================
def rotate_image(img_rgba):
    h, w = img_rgba.shape[:2]
    
    angle = random.uniform(-45, 45)
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        img_rgba, M, (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

# ==========================================
# 3. PERSPECTIVE
# ==========================================
def apply_perspective_tilt(img_rgba):
    h, w = img_rgba.shape[:2]
    src_pts = np.float32([[0,0],[w,0],[0,h],[w,h]])

    tilt = random.uniform(0.1, 0.35)
    dx, dy = w*tilt, h*tilt

    dst_pts = np.float32([
        [random.uniform(0, dx), random.uniform(0, dy)],
        [w - random.uniform(0, dx), random.uniform(0, dy)],
        [random.uniform(0, dx), h - random.uniform(0, dy)],
        [w - random.uniform(0, dx), h - random.uniform(0, dy)]
    ])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    tilted = cv2.warpPerspective(
        img_rgba, M, (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0,0,0,0)
    )

    new_pts = cv2.perspectiveTransform(src_pts.reshape(-1,1,2), M).reshape(-1,2)
    min_x, min_y = np.min(new_pts, axis=0)
    max_x, max_y = np.max(new_pts, axis=0)

    return tilted, (min_x, min_y, max_x, max_y)

# ==========================================
# 4. OVERLAY + LABEL
# ==========================================
def overlay_and_label(bg, box, bbox):
    bg_h, bg_w = bg.shape[:2]
    box_h, box_w = box.shape[:2]

    if bg_h < box_h*1.5 or bg_w < box_w*1.5:
        bg = cv2.resize(bg, (max(bg_w,int(box_w*1.5)), max(bg_h,int(box_h*1.5))))
        bg_h, bg_w = bg.shape[:2]

    scale = random.uniform(0.3, 0.7)
    new_w, new_h = int(box_w*scale), int(box_h*scale)
    box = cv2.resize(box, (new_w, new_h))

    x_off = random.randint(0, bg_w-new_w)
    y_off = random.randint(0, bg_h-new_h)

    alpha_s = box[:,:,3]/255.0
    alpha_l = 1.0 - alpha_s

    combined = bg.copy()
    for c in range(3):
        combined[y_off:y_off+new_h, x_off:x_off+new_w, c] = (
            alpha_s*box[:,:,c] + alpha_l*combined[y_off:y_off+new_h, x_off:x_off+new_w, c]
        )

    min_x, min_y, max_x, max_y = bbox
    min_x, max_x = min_x*scale, max_x*scale
    min_y, max_y = min_y*scale, max_y*scale

    abs_min_x, abs_max_x = x_off+min_x, x_off+max_x
    abs_min_y, abs_max_y = y_off+min_y, y_off+max_y

    x_c = ((abs_min_x+abs_max_x)/2)/bg_w
    y_c = ((abs_min_y+abs_max_y)/2)/bg_h
    w_n = (abs_max_x-abs_min_x)/bg_w
    h_n = (abs_max_y-abs_min_y)/bg_h

    return combined, np.clip([x_c,y_c,w_n,h_n],0,1)

# ==========================================
# MAIN LOOP
# ==========================================
print("🔥 Generating dataset...")

for i in range(TARGET_IMAGES):
    sym = cv2.imread(random.choice(symbol_paths))
    bg = cv2.imread(random.choice(bg_paths))

    if sym is None or bg is None:
        continue

    box = jadikan_kardus_realistis(sym)

    # 🔥 ROTATE
    box = rotate_image(box)

    # 🔥 PERSPECTIVE
    box, bbox = apply_perspective_tilt(box)

    combined, label = overlay_and_label(bg, box, bbox)

    # 🔥 AUGMENTASI TAMBAHAN
    if random.random() > 0.5:
        combined = cv2.GaussianBlur(combined,(3,3),0)

    if random.random() > 0.5:
        alpha = random.uniform(0.7,1.3)
        combined = np.clip(combined*alpha,0,255).astype(np.uint8)

    if random.random() > 0.5:
        noise = np.random.normal(0,5,combined.shape).astype(np.int16)
        combined = np.clip(combined.astype(np.int16)+noise,0,255).astype(np.uint8)

    final = cv2.resize(combined,(IMG_SIZE,IMG_SIZE))

    name = f"rill_kfs_{i:04d}"
    cv2.imwrite(f"{train_img_dir}/{name}.jpg", final)

    with open(f"{train_lab_dir}/{name}.txt","w") as f:
        f.write(f"{CLASS_ID} {label[0]:.6f} {label[1]:.6f} {label[2]:.6f} {label[3]:.6f}")

    if (i+1)%100==0:
        print(f"✅ {i+1} images done")

print("DONE 🔥 Dataset siap train!")
