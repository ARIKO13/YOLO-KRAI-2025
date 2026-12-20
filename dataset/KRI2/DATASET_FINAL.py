import os
import shutil

# Source folders
fek_img_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_FEK\images\train"
fek_img_val   = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_FEK\images\val"
fek_lab_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_FEK\labels\train"
fek_lab_val   = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_FEK\labels\val"

rill_img_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\images\train"
rill_img_val   = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\images\val"
rill_lab_train = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\labels\train"
rill_lab_val   = r"C:\Users\berd\Desktop\KRI2\HASIL_DATASET_RILL\labels\val"

# Destination
out_img_train = r"C:\Users\berd\Desktop\KRI2\DATASET_FINAL\images\train"
out_img_val   = r"C:\Users\berd\Desktop\KRI2\DATASET_FINAL\images\val"
out_lab_train = r"C:\Users\berd\Desktop\KRI2\DATASET_FINAL\labels\train"
out_lab_val   = r"C:\Users\berd\Desktop\KRI2\DATASET_FINAL\labels\val"

# Buat folder output
for d in [out_img_train, out_img_val, out_lab_train, out_lab_val]:
    os.makedirs(d, exist_ok=True)

def copy_all(src, dst):
    if not os.path.exists(src):
        print(f"⚠️ Folder tidak ditemukan: {src}")
        return
    for f in os.listdir(src):
        shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
    print(f"✅ Copied {src} → {dst}")

# Copy semua
copy_all(fek_img_train, out_img_train)
copy_all(fek_img_val,   out_img_val)
copy_all(fek_lab_train, out_lab_train)
copy_all(fek_lab_val,   out_lab_val)

copy_all(rill_img_train, out_img_train)
copy_all(rill_img_val,   out_img_val)
copy_all(rill_lab_train, out_lab_train)
copy_all(rill_lab_val,   out_lab_val)

print("🔥 DONE! Dataset final siap!")