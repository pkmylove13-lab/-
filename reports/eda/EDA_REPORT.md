# รายงานการสำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis Report)

**ชุดข้อมูล:** Flower Image Dataset (`aksha05/flower-image-dataset`)  
**เป้าหมาย:** วิเคราะห์คุณลักษณะ ความสมดุล มิติ และคุณสมบัติโฟโตเมตริกของชุดข้อมูล เพื่อกำหนดแนวทางการทำ Preprocessing และ Data Pipeline

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

| ดัชนีชี้วัด (Metric) | ค่าที่ตรวจพบ (Observed Value) | ความหมายและข้อประเมิน |
|---|---|---|
| **จำนวนรูปภาพทั้งหมด (Total Images)** | **733 ภาพ** | ชุดข้อมูลขนาดกะทัดรัด เหมาะสำหรับ Transfer Learning / Baseline Models |
| **จำนวนหมวดหมู่ (Total Classes)** | **10 คลาส** | ครอบคลุมชนิดดอกไม้ 10 สายพันธุ์ |
| **ไฟล์ที่เสียหาย/อ่านไม่ได้ (Corrupted Files)** | **0 ภาพ (0.0%)** | ความสมบูรณ์ของไฟล์ 100% ปลอดภัยต่อการเทรน |
| **ขนาดรวมทั้งหมด (Total Storage Footprint)** | **366.23 MB** | ขนาดไฟล์เฉลี่ยต่อภาพอยู่ที่ 511.63 KB |
| **อัตราส่วนความไม่สมดุล (Imbalance Ratio)** | **1.38:1** | ถือว่ามีความสมดุลสูงมาก (Well-Balanced Dataset) |

---

## 2. การวิเคราะห์การกระจายตัวของคลาส (Class Distribution & Balance)

### 📊 สรุปสถิติรายหมวดหมู่

| หมวดหมู่ (Class) | จำนวนภาพ (Count) | สัดส่วน (%) | ความละเอียดเฉลี่ย (Avg Resolution) | ขนาดไฟล์เฉลี่ย (Avg KB) | ความสว่างเฉลี่ย (Brightness) |
|---|---|---|---|---|---|
| **Daisies** | 83 | 11.32% | 1548 × 1281 px | 671.8 KB | 125.5 |
| **Lilies** | 81 | 11.05% | 1358 × 1108 px | 383.9 KB | 109.7 |
| **Gardenias** | 77 | 10.50% | 1243 × 1050 px | 363.3 KB | 101.3 |
| **Peonies** | 75 | 10.23% | 1341 × 1139 px | 438.8 KB | 109.8 |
| **Bougainvillea** | 74 | 10.10% | 1178 × 1006 px | 419.8 KB | 110.3 |
| **Garden roses** | 74 | 10.10% | 1312 × 1119 px | 431.6 KB | 123.8 |
| **Hibiscus** | 74 | 10.10% | 1340 × 1074 px | 508.3 KB | 94.3 |
| **Tulip** | 71 | 9.69% | 1292 × 1110 px | 515.6 KB | 110.9 |
| **Orchids** | 64 | 8.73% | 1778 × 1449 px | 639.4 KB | 121.3 |
| **Hydrangeas** | 60 | 8.19% | 1528 × 1254 px | 818.8 KB | 104.9 |

### 🖼️ กราฟแสดงการกระจายตัวของหมวดหมู่
![Class Distribution](./figures/class_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> - คลาสที่มีจำนวนภาพมากที่สุดคือ **Daisies** (83 ภาพ) คิดเป็น 11.3%
> - คลาสที่มีจำนวนภาพน้อยที่สุดคือ **Hydrangeas** (60 ภาพ) คิดเป็น 8.2%
> - ค่า **Imbalance Ratio เท่ากับ 1.38** ซึ่งน้อยกว่า 1.5:1 จึง**ไม่จำเป็นต้องทำ Oversampling หรือ Class Weighting รุนแรง** สามารถใช้ Stratified Split ธรรมดาได้ดีเยี่ยม

---

## 3. การวิเคราะห์มิติและความละเอียดภาพ (Dimensionality & Resolution Analysis)

| คุณสมบัติ (Dimension Metric) | ค่าต่ำสุด (Min) | ค่าเฉลี่ย (Mean) | มัธยฐาน (Median) | ค่าสูงสุด (Max) | ส่วนเบี่ยงเบนมาตรฐาน (Std) |
|---|---|---|---|---|---|
| **ความกว้าง (Width)** | 336 px | 1385.3 px | 1200 px | 5616 px | 884.4 px |
| **ความสูง (Height)** | 267 px | 1153.9 px | 1000 px | 6000 px | 744.5 px |
| **สัดส่วนภาพ (Aspect Ratio W/H)** | 0.51 | 1.24 | 1.33 | 3.36 | 0.35 |

### 🖼️ กราฟการกระจายตัวของความละเอียดและ Aspect Ratio
![Resolution Distribution](./figures/resolution_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> 1. **ขนาดภาพไม่เท่ากันอย่างมาก (Heterogeneous Resolutions)**: ภาพมีความกว้างตั้งแต่ 336 px ไปจนถึง 5616 px
> 2. **Aspect Ratio หลากหลาย**: สัดส่วนภาพส่วนใหญ่เป็นแนวนอน (Landscape) โดยมีค่ามัธยฐานอยู่ที่ 1.33
> 3. **ข้อเสนอแนะในการ Preprocess**:
>    - ต้องแปลงภาพทั้งหมดให้เป็นขนาดมาตรฐาน (Standardized Dimension) เช่น **224 × 224 px** หรือ **256 × 256 px** เพื่อให้เข้ากับโมเดล Convolutional Neural Networks (CNNs) / Vision Transformers (ViT)
>    - ควรใช้ High-Quality Resampling เช่น **Bicubic / Lanczos** หรือ Letterboxing (Aspect-ratio preserved resize with padding)

---

## 4. การวิเคราะห์คุณสมบัติทางสีและช่องสัญญาณ (Color & Photometric Analysis)

| แชนเนลสี (Color Channel) | ค่าความเข้มเฉลี่ย (Mean) | ค่าเบี่ยงเบนมาตรฐานเฉลี่ย (Avg Std) | ช่วงค่า (Range) |
|---|---|---|---|
| **Red Channel (R)** | 127.22 | 71.69 | [48.0, 244.3] |
| **Green Channel (G)** | 106.42 | 61.94 | [22.2, 238.4] |
| **Blue Channel (B)** | 94.61 | 68.52 | [5.3, 233.4] |

### 🖼️ กราฟการกระจายตัวของค่าสี RGB
![RGB Channel Distribution](./figures/rgb_channel_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> - แชนเนลสี **Red และ Green มีความหนาแน่นสูง** สอดคล้องกับภาพธรรมชาติที่มีใบไม้สีเขียวและกลีบดอกไม้โทนสีอุ่น/สดใส
> - ภาพทุกภาพมี 3 แชนเนลสี (RGB) ไม่พบภาพขาวดำ (Grayscale)
> - แนะนำให้ทำ **Min-Max Normalization ($[0, 1]$)** หรือ **Z-score Standardization** ตาม ImageNet Statistics $(\mu=[0.485, 0.456, 0.406], \sigma=[0.229, 0.224, 0.225])$ เมื่อนำไปเทรน

---

## 5. แกลเลอรีตัวอย่างข้อมูลแต่ละหมวดหมู่ (Sample Gallery)

![Sample Gallery](./figures/sample_gallery.png)

---

## 6. ข้อเสนอแนะและข้อกำหนดสำหรับขั้นตอนถัดไป (Recommendations for Pipeline)

1. **ขั้นตอน Image Preprocessing (`feat/imagepreprocessing`)**:
   - ปรับขนาดภาพให้เป็นมาตรฐาน **224 × 224 px** ด้วยอัลกอริทึม **Lanczos / Bicubic**
   - แปลง Color Mode ให้เป็น **RGB** 100%
   - ทำ Normalization แปลงค่า Pixel ให้อยู่ในช่วง $[0, 1]$
   - บันทึกภาพที่ผ่านการเตรียมไว้ในโฟลเดอร์ `data/processed/`

2. **ขั้นตอน Data Splitting (`feat/datasplitting`)**:
   - ใช้เทคนิค **Stratified Splitting** (รักษาอัตราส่วนของแต่ละคลาสให้เท่ากันทุกชุด)
   - แนะนำสัดส่วน **70% Training / 15% Validation / 15% Test**
   - กำหนด `random_state=42` เพื่อให้ผลลัพธ์สามารถทำซ้ำได้ (Reproducibility)
