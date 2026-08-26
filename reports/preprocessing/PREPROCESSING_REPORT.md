# รายงานการเตรียมข้อมูลรูปภาพ (Image Preprocessing Report)

**ชุดข้อมูล:** Flower Image Dataset  
**เป้าหมาย:** ปรับมาตรฐานขนาดภาพ (Standardized Dimension), จัดระเบียบโครงสร้างโฟลเดอร์ตามคลาส, ปรับคุณสมบัติสี (Color Standardization) และเตรียมชุดข้อมูลให้พร้อมสำหรับการเทรน Deep Learning Models

---

## 1. บทสรุปการประมวลผล (Preprocessing Summary)

| ดัชนีชี้วัด (Metric) | ค่าก่อนเตรียมข้อมูล (Raw) | ค่าหลังเตรียมข้อมูล (Preprocessed) | ผลลัพธ์ / การเปลี่ยนแปลง |
|---|---|---|---|
| **จำนวนภาพทั้งหมด (Total Images)** | 733 ภาพ | 733 ภาพ | สำเร็จ 100% (ล้มเหลว 0 ภาพ) |
| **ขนาดมิติของภาพ (Dimensions)** | แตกต่างกัน (336px - 5616px) | **224 × 224 px (Uniform)** | ขนาดมาตรฐานสำหรับโมเดล CNN/ViT |
| **พื้นที่จัดเก็บรวม (Total Storage)** | **366.23 MB** | **19.23 MB** | **ประหยัดพื้นที่ได้ 94.75%** |
| **ขนาดไฟล์เฉลี่ยต่อภาพ (Avg Size)** | 511.63 KB | 26.87 KB | โหลดเข้า Memory รวดเร็วขึ้นมาก |
| **รูปแบบสี (Color Mode)** | RGB | **Standard 3-Channel RGB** | ปราศจาก Alpha Channel / Corrupted profiles |

---

## 2. ขั้นตอนและอัลกอริทึมการ Preprocessing (Pipeline Architecture)

```
[Raw Flower Images] (Heterogeneous 336px - 5616px)
       │
       ▼
 1. Verification & Integrity Check (ตรวจสอบความถูกต้องของไฟล์)
       │
       ▼
 2. Color Space Standardization (แปลงเป็น Standard RGB 3 แชนเนล)
       │
       ▼
 3. High-Quality Anti-Aliasing Resizing (Lanczos Resampling -> 224x224 px)
       │
       ▼
 4. Structured Organization by Class (จัดเก็บแยกโฟลเดอร์ตามชนิดดอกไม้ 10 คลาส)
       │
       ▼
[Processed Dataset] -> data/processed/{class_name}/{filename}.jpg
```

### 🔍 รายละเอียดทางเทคนิค:
1. **Resampling Filter (Lanczos-8)**: 
   - ใช้อัลกอริทึม **Lanczos Resampling** ซึ่งเป็น Sinc-based Interpolation Filter คุณภาพสูง ช่วยรักษาขอบและรายละเอียดของกลีบดอกไม้ (Edge Details) ได้ดีกว่า Nearest Neighbor หรือ Bilinear
2. **Standard Resolution (224 × 224 px)**:
   - สอดคล้องกับขนาด Input Layer ของโมเดลยอดนิยม เช่น **ResNet-50, EfficientNet-B0/B2, MobileNetV3, Vision Transformer (ViT-B/16)**
3. **Storage Optimization**:
   - บันทึกด้วย JPEG compression (Quality = 95) ปรับแต่ง optimize flag ช่วยลดขนาดจาก 366.2 MB เหลือเพียง 19.2 MB ทำให้การทำ I/O DataLoader ทำงานได้เร็วขึ้นหลายเท่า

---

## 3. ตารางสรุปรายหมวดหมู่ (Class Preprocessing Statistics)

| หมวดหมู่ (Class) | จำนวนภาพ (Count) | ขนาดเดิมเฉลี่ย (Raw KB) | ขนาดใหม่เฉลี่ย (Proc KB) | % การลดขนาด (Saved) | Normalization Means [R, G, B] |
|---|---|---|---|---|---|
| **Bougainvillea** | 74 | 419.8 KB | 34.1 KB | -76.6% | [0.587, 0.357, 0.417] |
| **Daisies** | 83 | 671.8 KB | 24.7 KB | -84.3% | [0.488, 0.510, 0.409] |
| **Garden roses** | 74 | 431.6 KB | 28.4 KB | -79.9% | [0.544, 0.469, 0.417] |
| **Gardenias** | 77 | 363.3 KB | 23.0 KB | -78.2% | [0.378, 0.420, 0.327] |
| **Hibiscus** | 74 | 508.3 KB | 25.2 KB | -79.7% | [0.473, 0.337, 0.270] |
| **Hydrangeas** | 60 | 818.8 KB | 33.0 KB | -85.9% | [0.397, 0.418, 0.411] |
| **Lilies** | 81 | 383.9 KB | 27.9 KB | -81.9% | [0.523, 0.403, 0.326] |
| **Orchids** | 64 | 639.4 KB | 22.2 KB | -83.4% | [0.555, 0.441, 0.448] |
| **Peonies** | 75 | 438.8 KB | 28.8 KB | -80.9% | [0.508, 0.400, 0.385] |
| **Tulip** | 71 | 515.6 KB | 22.0 KB | -80.7% | [0.528, 0.411, 0.317] |

---

## 4. ภาพเปรียบเทียบก่อนและหลังการ Preprocess (Visual Comparison)

### 🖼️ ตัวอย่างภาพ Before vs. After
![Before After Comparison](./figures/before_after_comparison.png)

### 📊 สรุปการลดขนาดพื้นที่จัดเก็บและ Distribution
![Preprocessing Comparison](./figures/preprocessing_comparison.png)

---

## 5. คู่มือการนำไปใช้งานในโมเดล (Model Integration Guidelines)

เมื่อนำชุดข้อมูลใน `data/processed/` ไปใช้งานใน PyTorch หรือ TensorFlow แนะนำให้ใช้ Pipeline ดังนี้:

### PyTorch DataLoader Example:
```python
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

# Transform Pipeline for Preprocessed Data
train_transforms = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(), # แปลงค่า Pixel เป็นช่วง [0.0, 1.0]
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet Stats
])

dataset = ImageFolder(root="data/processed", transform=train_transforms)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=2)
```

---

## 6. ข้อเสนอแนะสำหรับขั้นตอนถัดไป (`feat/datasplitting`)
- ข้อมูลที่ Preprocessed เรียบร้อยแล้วใน `data/processed/` พร้อมนำไปทำการแบ่งข้อมูลแบบ **Stratified Train / Validation / Test Split (70:15:15)** ในขั้นตอนต่อไป
