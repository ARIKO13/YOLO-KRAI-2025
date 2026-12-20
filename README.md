# YOLO-KRAI-2025

Proyek deteksi objek berbasis **YOLOv8n** untuk robot. Model dilatih untuk mengenali dua kelas objek target — **`rill`** (*real*/asli) dan **`fek`** (*fake*/palsu) — dari kamera robot secara real-time. Dataset dan seluruh hasil training diarsipkan di sini sebagai cadangan dan dokumentasi.

## Struktur Repo

```
YOLO-KRAI-2025/
├── dataset/
│   └── KRI2/                    # dataset + script (asal: KRI2.zip)
│       ├── DATASET_FINAL/       # dataset final: 1.599 train + 401 val
│       │   ├── images/          # 2.000 gambar JPG 640x640
│       │   ├── labels/          # anotasi format YOLO (.txt)
│       │   └── data.yaml
│       ├── HASIL_DATASET_RILL/  # 1.002 gambar kelas rill
│       ├── HASIL_DATASET_FEK/   # 998 gambar kelas fek
│       ├── DATASET_FINAL.py     # script pembentukan dataset final
│       └── Train*.py            # script training per kelas
├── weights/                     # bobot hasil training (.pt)
│   ├── dataset_final_train1/    # run pertama (50 epoch, CPU)
│   ├── dataset_final_train4/    # 30 epoch, GPU, dari yolov8n.pt
│   ├── dataset_final_train5/    # run terakhir: resume s.d. 120 epoch
│   ├── dataset_final_train5_resume/
│   ├── dataset_robocon_rill_train1/  # dataset lain, 1 kelas (kfs)
│   └── pretrained/              # yolov8n.pt & yolo11n.pt (pretrained COCO)
└── runs/                        # log & grafik tiap run
    ├── dataset_final_train..train5/
    ├── dataset_robocon_rill_train..train4/
    ├── root_*/                  # run di folder root workspace
    └── root_predict/            # hasil prediksi video (0.avi)
```

## Dataset

| Bagian | Jumlah gambar | Keterangan |
|---|---|---|
| `DATASET_FINAL/images/train` | 1.599 | data latih |
| `DATASET_FINAL/images/val` | 401 | data validasi |
| `HASIL_DATASET_RILL` | 1.002 | kumpulan per kelas `rill` |
| `HASIL_DATASET_FEK` | 998 | kumpulan per kelas `fek` |

Konfigurasi kelas (`dataset/KRI2/DATASET_FINAL/data.yaml`):

```yaml
nc: 2
names: ['rill', 'fek']
```

## Model & Hasil Training

Run paling akhir: `dataset_final_train5` — model **YOLOv8n**, dilatih lanjutan (resume) hingga **120 epoch** di GPU, `imgsz=416`, `batch=16`.

| Run | Epoch | Perangkat | Bobot |
|---|---|---|---|
| `dataset_final_train1` | 50 | CPU | 18,4 MB |
| `dataset_final_train4` | 30 | GPU | 6,2 MB |
| `dataset_final_train5` | 120 (resume) | GPU | 6,2 MB |
| `dataset_robocon_rill_train1` | 50 | GPU | 6,2 MB |

Metrik validasi run terakhir (`runs/dataset_final_train5/results.csv`): **mAP50-95 ≈ 0,995**, precision ≈ 0,9997, recall ≈ 1,0.

## Cara Pakai

Instalasi:

```bash
pip install ultralytics
```

Inferensi (deteksi) dengan model terbaik:

```bash
yolo predict model=weights/dataset_final_train5/best.pt source=video.mp4 conf=0.5
```

Contoh Python — deteksi kotak dan ambil posisinya untuk kendali robot:

```python
from ultralytics import YOLO
import cv2

model = YOLO("weights/dataset_final_train5/best.pt")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    for box in model(frame)[0].boxes:
        cls  = int(box.cls[0])            # 0 = rill, 1 = fek
        conf = float(box.conf[0])
        x, y, w, h = box.xywh[0]          # posisi pusat kotak (pixel)
        offset_x = x - frame.shape[1] / 2  # selisih dari tengah layar
        if conf > 0.5:
            print(f"kelas={cls} conf={conf:.2f} offset_x={offset_x:.0f}")
```

Melanjutkan training:

```bash
yolo train model=weights/dataset_final_train5/last.pt resume=True
```

## Catatan

- `data.yaml` di repo ini sudah diubah ke path relatif (`path: .`) agar bisa langsung dipakai di komputer mana pun.
- Bagian workspace asli yang **tidak** di-push (ukuran tidak layak untuk GitHub): `venv/` (virtual environment), `dataset_baru_fix/` (~4,4 GB hasil augmentasi lighting & rotasi), `dataset/train`, `dataset_robocon_feker/`, dan library bawaan. Semuanya masih tersimpan aman di Google Drive.
- Label tiap gambar berformat YOLO `.txt` (satu file per gambar, satu baris per objek: `class x_center y_center width height`).
