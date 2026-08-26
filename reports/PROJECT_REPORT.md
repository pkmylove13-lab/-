# รายงานสรุปภาพรวมโปรเจกต์ (Full Project Executive Report)

**ชื่อโปรเจกต์:** การพัฒนาระบบรวบรวม วิเคราะห์ และเตรียมข้อมูลชุดภาพดอกไม้ (Flower Image Dataset Pipeline)  
**แหล่งข้อมูล:** [Kaggle: aksha05/flower-image-dataset](https://www.kaggle.com/datasets/aksha05/flower-image-dataset)  
**ภาษาและเครื่องมือ:** Python 3.14+, Git, KaggleHub API, Pillow, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

โปรเจกต์นี้ได้รับการพัฒนาขึ้นเพื่อสร้าง Data Pipeline แบบอัตโนมัติตามหลักวิศวกรรมข้อมูลและวิทยาศาสตร์ข้อมูล (Data Science & MLOps Standards) ตั้งแต่การดึงข้อมูลจาก Kaggle ผ่าน API, การสำรวจและวิเคราะห์ข้อมูลเชิงลึก (EDA), การเตรียมและแปลงขนาดภาพ (Preprocessing) ไปจนถึงการแบ่งชุดข้อมูลแบบแบ่งชั้นภูมิ (Stratified Splitting) เพื่อป้องกัน Data Leakage และพร้อมสำหรับการเทรนโมเดล Deep Learning ทันที

```
                      ┌─────────────────────────────────────────┐
                      │   1. Data Collection (KaggleHub API)    │
                      │        733 ภาพ / 10 หมวดหมู่ดอกไม้       │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │  2. Exploratory Data Analysis (EDA)     │
                      │  วิเคราะห์ความสมดุล มิติ แชนเนลสี คุณภาพ │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │    3. Image Preprocessing (224x224)     │
                      │  Lanczos Filter, RGB, ลดขนาด -94.75%    │
                      └────────────────────┬────────────────────┘
                                           │
                                           ▼
                      ┌─────────────────────────────────────────┐
                      │      4. Stratified Data Splitting       │
                      │   Train: 513 | Val: 110 | Test: 110     │
                      └─────────────────────────────────────────┘
```

---

## 2. สรุปผลการดำเนินงานในแต่ละขั้นตอน (Pipeline Stages & Key Results)

### ขั้นตอนที่ 1: การรวบรวมข้อมูล (Data Collection)
- **เครื่องมือ:** `kagglehub`, `python-dotenv`
- **Script:** `src/download_data.py`
- **ผลลัพธ์:** ดาวน์โหลดชุดข้อมูลภาพดอกไม้ 10 ชนิด รวม 733 ภาพ มาจัดเก็บในเครื่องที่ `data/flowers/` อย่างปลอดภัย โดยมี `.gitignore` ป้องกันไม่ให้ภาพและ API Key หลุดขึ้น GitHub

---

### ขั้นตอนที่ 2: การสำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis - EDA)
- **Script:** `src/eda.py`
- **รายงานฉบับเต็ม:** [reports/eda/EDA_REPORT.md](eda/EDA_REPORT.md)
- **ผลการวิเคราะห์ที่สำคัญ:**
  1. **ความสมบูรณ์ของไฟล์ (Integrity):** ภาพทั้งหมด 733 ภาพ อ่านได้สมบูรณ์ ไม่พบไฟล์เสีย (Corrupted = 0%)
  2. **ความสมดุลของคลาส (Class Balance):** อัตราส่วนระหว่างคลาสที่มีภาพมากที่สุด (Daisies: 83 ภาพ) และน้อยที่สุด (Hydrangeas: 60 ภาพ) มีค่า **Imbalance Ratio เพียง 1.38:1** ซึ่งมีความสมดุลสูงมาก
  3. **มิติและความละเอียดภาพ (Resolutions):** ภาพมีความละเอียดหลากหลายมาก ตั้งแต่ $336 \times 267$ px ไปจนถึง $5616 \times 6000$ px (เฉลี่ย $1385 \times 1154$ px) จึงจำเป็นต้องทำ Standardized Resizing
  4. **คุณสมบัติสี (Photometric Analysis):** ภาพทุกภาพเป็น Color Mode RGB สมบูรณ์ แชนเนลสี Red และ Green มีค่าเฉลี่ยสูง สอดคล้องกับธรรมชาติของดอกไม้และใบไม้

---

### ขั้นตอนที่ 3: การเตรียมข้อมูลรูปภาพ (Image Preprocessing)
- **Script:** `src/preprocess.py`
- **รายงานฉบับเต็ม:** [reports/preprocessing/PREPROCESSING_REPORT.md](preprocessing/PREPROCESSING_REPORT.md)
- **ผลการประมวลผลที่สำคัญ:**
  1. **Standardized Dimension:** ปรับขนาดภาพทั้งหมดเป็น **$224 \times 224$ px** ซึ่งเป็นขนาดมาตรฐานสากลสำหรับโมเดล Vision Transformers (ViT) และ Convolutional Neural Networks (CNNs เช่น ResNet, EfficientNet, MobileNet)
  2. **High-Quality Lanczos Resampling:** ใช้อัลกอริทึม Lanczos Sinc-based Interpolation รักษาขอบคมชัดและรายละเอียดของกลีบดอกไม้
  3. **การลดขนาดพื้นที่จัดเก็บ (Storage Optimization):** ลดขนาดพื้นที่จัดเก็บจาก **366.23 MB เหลือเพียง 19.23 MB (ประหยัดพื้นที่ 94.75%)** ช่วยเพิ่มความเร็วในการโหลด DataLoader เข้า GPU/Memory ได้อย่างมหาศาล

---

### ขั้นตอนที่ 4: การแบ่งชุดข้อมูล (Stratified Data Splitting)
- **Script:** `src/data_split.py`
- **รายงานฉบับเต็ม:** [reports/datasplitting/DATA_SPLIT_REPORT.md](datasplitting/DATA_SPLIT_REPORT.md)
- **สัดส่วนการแบ่งข้อมูล:**
  - **Training Set (70%):** 513 ภาพ (สำหรับ Train Model Parameters)
  - **Validation Set (15%):** 110 ภาพ (สำหรับ Tune Hyperparameters & Early Stopping)
  - **Test Set (15%):** 110 ภาพ (สำหรับ Final Unbiased Generalization Evaluation)
- **การรับประกันคุณภาพ:**
  - ใช้ **Stratified Sampling** ควบคุมให้ทุกชุดข้อมูลมีสัดส่วนของทั้ง 10 คลาสตรงกับความเป็นจริง
  - ยืนยัน **Zero Data Leakage** ด้วย Set Intersection Assertions ($Train \cap Val \cap Test = \emptyset$)
  - กำหนด `random_state = 42` เพื่อความสามารถในการทำซ้ำได้ 100% (Reproducibility)

---

## 3. ตารางสรุปการแจกแจงชุดข้อมูล (Comprehensive Split Distribution Matrix)

| หมวดหมู่ดอกไม้ (Flower Class) | จำนวนภาพเดิม (Raw) | Train Set (70%) | Val Set (15%) | Test Set (15%) | % ของชุดข้อมูลทั้งหมด |
|---|---|---|---|---|---|
| **Bougainvillea (เฟื่องฟ้า)** | 74 | 52 | 11 | 11 | 10.10% |
| **Daisies (เดซี่)** | 83 | 58 | 13 | 12 | 11.32% |
| **Garden roses (กุหลาบ)** | 74 | 52 | 11 | 11 | 10.10% |
| **Gardenias (พุด)** | 77 | 54 | 12 | 11 | 10.50% |
| **Hibiscus (ชบา)** | 74 | 52 | 11 | 11 | 10.10% |
| **Hydrangeas (ไฮเดรนเยีย)** | 60 | 42 | 9 | 9 | 8.19% |
| **Lilies (ลิลลี่)** | 81 | 56 | 12 | 13 | 11.05% |
| **Orchids (กล้วยไม้)** | 64 | 45 | 9 | 10 | 8.73% |
| **Peonies (โบตั๋น)** | 75 | 52 | 11 | 12 | 10.23% |
| **Tulip (ทิวลิป)** | 71 | 50 | 11 | 10 | 9.69% |
| **รวมทั้งหมด (Total)** | **733** | **513 (70.0%)** | **110 (15.0%)** | **110 (15.0%)** | **100.0%** |

---

## 4. โครงสร้างโฟลเดอร์ของโปรเจกต์ (Project Structure)

```
โปรเจค ครูนิว/
├── .env                              # Kaggle API Token (Git-ignored)
├── .env.example                      # Template ตัวอย่างการตั้งค่า Token
├── .gitignore                        # กฎการละเว้นโฟลเดอร์ data/ และ Secrets
├── pipeline.bat                      # สคริปต์รัน Pipeline ทั้งหมดในคลิกเดียว
├── run_pipeline.bat                  # Shortcut สคริปต์รัน Pipeline
├── requirements.txt                  # รายการ Dependencies ทั้งหมด
├── README.md                         # คู่มือและเอกสารการใช้งานโปรเจกต์
├── src/                              # โฟลเดอร์รวม Source Code ทั้งหมด
│   ├── download_data.py              # ดาวน์โหลดชุดข้อมูลจาก Kaggle
│   ├── eda.py                        # สำรวจและสร้างรายงาน EDA
│   ├── preprocess.py                 # ปรับขนาดและเตรียมภาพ 224x224
│   └── data_split.py                 # แบ่งชุดข้อมูล Train/Val/Test
├── data/                             # ข้อมูลในเครื่อง (Git-ignored)
│   ├── flowers/                      # Raw Images (733 ภาพ)
│   ├── processed/                    # Preprocessed Images (224x224 px)
│   └── splits/                       # Train (513), Val (110), Test (110)
└── reports/                          # เอกสารรายงานและแผนภูมิวิเคราะห์
    ├── PROJECT_REPORT.md             # รายงานสรุปภาพรวมโปรเจกต์ฉบับสมบูรณ์
    ├── eda/                          # รายงาน EDA และกราฟ 5 ภาพ
    ├── preprocessing/                # รายงาน Preprocessing และภาพเปรียบเทียบ
    └── datasplitting/                # รายงาน Data Splitting และ Matrix
```

---

## 5. วิธีการรันระบบอัตโนมัติ (Automated Pipeline Execution)

สามารถรัน Pipeline ทั้งหมดตั้งแต่ดาวน์โหลด วิเคราะห์ เตรียมภาพ และแบ่งชุดข้อมูลได้ในคลิกเดียวผ่านไฟล์ Batch:

```cmd
run_pipeline.bat
```
หรือรันแยกทีละโมดูลผ่าน Python:
```bash
python src/download_data.py
python src/eda.py
python src/preprocess.py
python src/data_split.py
```
