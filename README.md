# Flower Image Dataset Project

โปรเจกต์เก็บรวบรวมและประมวลผลข้อมูลชุดภาพดอกไม้ (Flower Image Dataset) จาก Kaggle

## 🌿 Feature: Data Collection (`feat/datacollection`)

ส่วนการดึงชุดข้อมูลภาพดอกไม้ (`aksha05/flower-image-dataset`) ผ่าน Kaggle API ด้วย `kagglehub`

### โครงสร้างชุดข้อมูล
- **โฟลเดอร์ปลายทาง**: `data/flowers/` (ถูกละเว้นโดย `.gitignore` ไม่ให้อัปโหลดขึ้น Git)
- **หมวดหมู่ดอกไม้** (ทั้งหมด 733 ภาพ):
  - Bougainvillea (ดอกเฟื่องฟ้า)
  - Daisies (ดอกเดซี่)
  - Garden roses (ดอกกุหลาบ)
  - Gardenias (ดอกพุด)
  - Hibiscus (ดอกชบา)
  - Hydrangeas (ดอกไฮเดรนเยีย)
  - Lilies (ดอกลิลลี่)
  - Orchids (ดอกกล้วยไม้)
  - Peonies (ดอกโบตั๋น)
  - Tulip (ดอกทิวลิป)

---

## 🚀 วิธีการติดตั้งและการใช้งาน

### 1. ติดตั้ง Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. ตั้งค่า Kaggle API Token
คัดลอกไฟล์ `.env.example` เป็น `.env` และระบุ Token ของคุณ:
```env
KAGGLE_API_TOKEN=KGAT_...
```

### 3. รัน Script ดาวน์โหลดข้อมูล
```bash
python download_data.py
```
