# 🌸 Flower Image Dataset - Data Engineering & ML Pipeline

ระบบรวบรวม วิเคราะห์ข้อมูลเชิงลึก (EDA) เตรียมข้อมูลรูปภาพ (Preprocessing) และแบ่งชุดข้อมูล (Stratified Data Splitting) แบบครบวงจรสำหรับชุดข้อมูลภาพดอกไม้ 10 สายพันธุ์จาก Kaggle

[![Python Version](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)]()
[![Dataset](https://img.shields.io/badge/Kaggle-Flower%20Dataset-20BEFF.svg)](https://www.kaggle.com/datasets/aksha05/flower-image-dataset)

---

## 📑 สารบัญ (Table of Contents)
- [ภาพรวมโปรเจกต์ (Project Overview)](#-ภาพรวมโปรเจกต์-project-overview)
- [โครงสร้างโปรเจกต์ (Project Structure)](#-โครงสร้างโปรเจกต์-project-structure)
- [การติดตั้งและการตั้งค่า (Installation & Setup)](#-การติดตั้งและการตั้งค่า-installation--setup)
- [การรัน Pipeline แบบอัตโนมัติ (Pipeline Automation)](#-การรัน-pipeline-แบบอัตโนมัติ-pipeline-automation)
- [รายละเอียดโมดูลและรายงาน (Modules & Reports)](#-รายละเอียดโมดูลและรายงาน-modules--reports)
  - [1. Data Collection](#1-data-collection-srcdownload_datapy)
  - [2. Exploratory Data Analysis (EDA)](#2-exploratory-data-analysis-srcedapy)
  - [3. Image Preprocessing](#3-image-preprocessing-srcpreprocesspy)
  - [4. Stratified Data Splitting](#4-stratified-data-splitting-srcdata_splitpy)
- [ตัวอย่างการนำไปเทรนโมเดล (Model Training Integration)](#-ตัวอย่างการนำไปเทรนโมเดล-model-training-integration)

---

## 🎯 ภาพรวมโปรเจกต์ (Project Overview)

โปรเจกต์นี้ถูกออกแบบมาเพื่อรองรับกระบวนการเตรียมข้อมูลภาพดอกไม้ (`aksha05/flower-image-dataset`) จำนวน 733 ภาพ ครอบคลุม 10 หมวดหมู่ สำหรับงาน Computer Vision และ Deep Learning (Image Classification):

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

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```
โปรเจค ครูนิว/
├── .env                              # Kaggle API Token (Git-ignored)
├── .env.example                      # Template ตัวอย่างการตั้งค่า Token
├── .gitignore                        # กฎการละเว้นไฟล์ภาพ (data/) และ Secrets
├── pipeline.bat                      # สคริปต์รัน Pipeline ทั้งหมดในคลิกเดียว
├── run_pipeline.bat                  # ทางลัดสำหรับรัน Pipeline (.bat)
├── requirements.txt                  # รายการ Dependencies ทั้งหมด
├── README.md                         # คู่มือและเอกสารการใช้งานโปรเจกต์
├── src/                              # โฟลเดอร์รวม Source Code
│   ├── download_data.py              # ดาวน์โหลดชุดข้อมูลจาก Kaggle
│   ├── eda.py                        # สำรวจและสร้างรายงาน EDA
│   ├── preprocess.py                 # ปรับขนาดและเตรียมภาพเป็น 224x224 px
│   └── data_split.py                 # แบ่งชุดข้อมูล Train/Val/Test แบบ Stratified
├── data/                             # โฟลเดอร์ข้อมูลในเครื่อง (Git-ignored)
│   ├── flowers/                      # Raw Dataset (733 ภาพ, 10 คลาส)
│   ├── processed/                    # Preprocessed Images (224x224 px)
│   └── splits/                       # Train (513), Val (110), Test (110)
└── reports/                          # รายงานผลวิเคราะห์ (.md) และกราฟประกอบ
    ├── PROJECT_REPORT.md             # รายงานสรุปภาพรวมโปรเจกต์ฉบับสมบูรณ์
    ├── eda/                          # รายงาน EDA และแผนภูมิ 5 รูปแบบ
    │   ├── EDA_REPORT.md
    │   ├── dataset_metadata.csv
    │   └── figures/
    ├── preprocessing/                # รายงานการ Preprocess และภาพเปรียบเทียบ
    │   ├── PREPROCESSING_REPORT.md
    │   ├── processed_metadata.csv
    │   └── figures/
    └── datasplitting/                # รายงาน Data Splitting และ Matrix
        ├── DATA_SPLIT_REPORT.md
        ├── split_metadata.csv
        └── figures/
```

---

## ⚙️ การติดตั้งและการตั้งค่า (Installation & Setup)

### 1. ติดตั้ง Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. กำหนด Kaggle API Token
สร้างไฟล์ `.env` ใน Root Directory และใส่ Token ของคุณ:
```env
KAGGLE_API_TOKEN=KGAT_your_api_token_here
```

---

## 🚀 การรัน Pipeline แบบอัตโนมัติ (Pipeline Automation)

สามารถรันทุกขั้นตอนตั้งแต่ต้นจนจบ (Download -> EDA -> Preprocess -> Split) ได้โดยตรงผ่านคำสั่ง:

### บน Windows:
ดับเบิลคลิกไฟล์ **`run_pipeline.bat`** หรือสั่งผ่าน Command Prompt / PowerShell:
```cmd
run_pipeline.bat
```

---

## 🔍 รายละเอียดโมดูลและรายงาน (Modules & Reports)

### 1. Data Collection (`src/download_data.py`)
- ดาวน์โหลดชุดข้อมูลจาก Kaggle API ด้วย `kagglehub`
- ซิงก์ไฟล์เข้าสู่ `data/flowers/` โดยไม่ผ่าน Git Tracking
- **คำสั่งรัน:** `python src/download_data.py`

### 2. Exploratory Data Analysis (`src/eda.py`)
- ตรวจสอบความถูกต้องและสถิติมิติ ความสว่าง และแชนเนลสี RGB
- **รายงานฉบับเต็ม:** [reports/eda/EDA_REPORT.md](reports/eda/EDA_REPORT.md)
- **สรุปผลวิเคราะห์:**
  - จำนวนภาพทั้งหมด: **733 ภาพ**, 10 คลาส, ความสมบูรณ์ 100% (ไม่มีไฟล์เสีย)
  - ความสมดุลของคลาส: **Imbalance Ratio = 1.38:1** (มีความสมดุลสูงมาก)
- **คำสั่งรัน:** `python src/eda.py`

### 3. Image Preprocessing (`src/preprocess.py`)
- ปรับมาตรฐานขนาดภาพเป็น **$224 \times 224$ px (Lanczos Filter)** และจัดโฟลเดอร์ตามคลาส
- **รายงานฉบับเต็ม:** [reports/preprocessing/PREPROCESSING_REPORT.md](reports/preprocessing/PREPROCESSING_REPORT.md)
- **สรุปผลการประมวลผล:**
  - ลดขนาดพื้นที่จัดเก็บจาก **366.23 MB เหลือ 19.23 MB (ประหยัดพื้นที่ 94.75%)**
- **คำสั่งรัน:** `python src/preprocess.py`

### 4. Stratified Data Splitting (`src/data_split.py`)
- แบ่งชุดข้อมูลเป็น Train (70%), Validation (15%), Test (15%) แบบแบ่งชั้นภูมิ
- **รายงานฉบับเต็ม:** [reports/datasplitting/DATA_SPLIT_REPORT.md](reports/datasplitting/DATA_SPLIT_REPORT.md)
- **สรุปการแบ่งชุดข้อมูล:**
  - **Training Set (70%):** 513 ภาพ
  - **Validation Set (15%):** 110 ภาพ
  - **Test Set (15%):** 110 ภาพ
  - ปราศจาก Data Leakage ($Train \cap Val \cap Test = \emptyset$) ด้วย `random_state=42`
- **คำสั่งรัน:** `python src/data_split.py`

---

## 🧠 ตัวอย่างการนำไปเทรนโมเดล (Model Training Integration)

### PyTorch (Torchvision):
```python
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_loader = DataLoader(ImageFolder("data/splits/train", transform=transform), batch_size=32, shuffle=True)
val_loader   = DataLoader(ImageFolder("data/splits/val", transform=transform), batch_size=32, shuffle=False)
test_loader  = DataLoader(ImageFolder("data/splits/test", transform=transform), batch_size=32, shuffle=False)
```

### TensorFlow / Keras:
```python
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory("data/splits/train", image_size=(224, 224), batch_size=32)
val_ds   = tf.keras.utils.image_dataset_from_directory("data/splits/val", image_size=(224, 224), batch_size=32)
test_ds  = tf.keras.utils.image_dataset_from_directory("data/splits/test", image_size=(224, 224), batch_size=32)
```

---

## 📄 รายงานภาพรวมฉบับสมบูรณ์ (Full Executive Report)
อ่านรายงานภาพรวมโปรเจกต์ฉบับเต็มได้ที่ **[reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md)**
