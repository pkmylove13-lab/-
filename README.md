# Flower Image Dataset Project

โปรเจกต์เก็บรวบรวมและประมวลผลข้อมูลชุดภาพดอกไม้ (Flower Image Dataset) จาก Kaggle

## 📁 โครงสร้างโปรเจกต์ (Project Structure)
```
├── .env.example              # ตัวอย่างการตั้งค่า Environment / API Keys
├── .gitignore                # ป้องกันการ Track ภาพและ Secrets ขึ้น Git
├── requirements.txt          # รายการ Library dependencies
├── README.md                 # เอกสารโปรเจกต์
├── src/                      # Source code ทั้งหมดของโปรเจกต์
│   ├── download_data.py      # Script ดาวน์โหลดชุดข้อมูลจาก Kaggle
│   ├── eda.py                # Script สำรวจและวิเคราะห์ข้อมูล (EDA)
│   ├── preprocess.py         # Script การเตรียมและแปลงขนาดภาพ (Preprocessing)
│   └── data_split.py         # Script แบ่งข้อมูล (Train/Val/Test Split)
├── data/                     # โฟลเดอร์เก็บข้อมูล (Git-ignored)
│   ├── flowers/              # ภาพต้นฉบับ (Raw Dataset)
│   ├── processed/            # ภาพที่ผ่านการ Preprocessing
│   └── splits/               # ข้อมูลที่แบ่งชุด Train/Val/Test
└── reports/                  # โฟลเดอร์เก็บเอกสารรายงานและกราฟวิเคราะห์
```

---

## 🌿 Feature: Data Collection (`feat/datacollection`)

ส่วนการดึงชุดข้อมูลภาพดอกไม้ (`aksha05/flower-image-dataset`) ผ่าน Kaggle API ด้วย `kagglehub`

### 🚀 วิธีการติดตั้งและการใช้งาน

#### 1. ติดตั้ง Dependencies
```bash
python -m pip install -r requirements.txt
```

#### 2. ตั้งค่า Kaggle API Token
คัดลอกไฟล์ `.env.example` เป็น `.env` และระบุ Token ของคุณ:
```env
KAGGLE_API_TOKEN=KGAT_...
```

#### 3. รัน Script ดาวน์โหลดข้อมูล
```bash
python src/download_data.py
```
