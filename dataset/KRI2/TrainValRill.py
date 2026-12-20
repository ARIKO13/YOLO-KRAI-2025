import os
import random
import shutil

img_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\images\train"
lab_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\labels\train"
img_val = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\images\val"
lab_val = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\labels\val"

os.makedirs(img_val, exist_ok=True)
os.makedirs(lab_val, exist_ok=True)

files = [f for f in os.listdir(img_train) if f.endswith(".jpg")]
random.shuffle(files)

split_ratio = 0.2
split_count = int(len(files) * split_ratio)

for f in files[:split_count]:
    shutil.move(os.path.join(img_train, f), os.path.join(img_val, f))
    shutil.move(os.path.join(lab_train, f.replace(".jpg", ".txt")),
                os.path.join(lab_val, f.replace(".jpg", ".txt")))

print("DONE BRO 🔥 Dataset sudah kebagi train/val")
