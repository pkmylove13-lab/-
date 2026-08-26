# รายงานการแบ่งชุดข้อมูล (Data Splitting Report)

**ชุดข้อมูล:** Preprocessed Flower Image Dataset (224 × 224 px)  
**เป้าหมาย:** แบ่งชุดข้อมูลออกเป็น Training, Validation และ Test Sets ตามหลักการ Machine Learning สากลโดยใช้เทคนิค Stratified Splitting เพื่อป้องกัน Data Leakage และรักษาอัตราส่วนการกระจายตัวของคลาสอย่างแม่นยำ

---

## 1. บทสรุปการแบ่งชุดข้อมูล (Data Splitting Summary)

| ชุดข้อมูล (Split Set) | สัดส่วนเป้าหมาย (Target Ratio) | จำนวนรูปภาพจริง (Sample Count) | สัดส่วนจริง (%) | วัตถุประสงค์การใช้งาน (Usage Purpose) |
|---|---|---|---|---|
| **Training Set (ชุดฝึกสอน)** | **70%** | **513 ภาพ** | **69.99%** | ใช้สำหรับ Train Model Parameters และ Feature Learning |
| **Validation Set (ชุดประเมินผลระหว่างเทรน)** | **15%** | **110 ภาพ** | **15.01%** | ใช้สำหรับ Hyperparameter Tuning และ Early Stopping |
| **Test Set (ชุดทดสอบอิสระ)** | **15%** | **110 ภาพ** | **15.01%** | ใช้สำหรับประเมิน Final Generalization Metrics แบบ Blind Test |
| **รวมทั้งหมด (Total)** | **100%** | **733 ภาพ** | **100.0%** | ปราศจาก Data Leakage ($Train \cap Val \cap Test = \emptyset$) |

---

## 2. วิธีการและหลักการแบ่งข้อมูล (Methodology & Rationale)

```
                       [Preprocessed Dataset: 733 Images]
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼ (70% Stratified)                    ▼ (30% Temp Stratified)
            [Training Set: 513 Images]            [Temp Set: 220 Images]
                                                          │
                                         ┌────────────────┴────────────────┐
                                         ▼ (50% of Temp = 15%)             ▼ (50% of Temp = 15%)
                              [Validation Set: 110 Images]        [Test Set: 110 Images]
```

### 🔍 หลักการทางวิทยาศาสตร์ข้อมูลที่ใช้:
1. **Stratified Sampling (การสุ่มแบบแบ่งชั้นภูมิ)**:
   - รักษาอัตราส่วนของทั้ง 10 คลาสดอกไม้ในทุกชุดข้อมูลให้ใกล้เคียงกับสัดส่วนจริงของ Dataset มากที่สุด ป้องกันปัญหา Sampling Bias
2. **Reproducibility (การทำซ้ำได้ 100%)**:
   - กำหนดค่าสุ่มตายตัว `random_state = 42` ทำให้สามารถสร้างชุดข้อมูลเดิมได้อย่างแม่นยำทุกครั้ง
3. **Strict Disjoint Partitioning (การแยกชุดข้อมูลเด็ดขาด)**:
   - ตรวจสอบและยืนยันด้วย Automated Assertions ว่าไม่มีรูปภาพใดปรากฏซ้ำข้ามเซ็ต ป้องกัน **Data Snooping / Information Leakage**

---

## 3. ตารางแจกแจงจำนวนภาพรายคลาส (Per-Class Stratification Matrix)

| หมวดหมู่ (Class) | Train (ภาพ) | Val (ภาพ) | Test (ภาพ) | รวม (Total) | Train % | Val % | Test % |
|---|---|---|---|---|---|---|---|
| **Bougainvillea** | 52 | 11 | 11 | **74** | 70.3% | 14.9% | 14.9% |
| **Daisies** | 58 | 13 | 12 | **83** | 69.9% | 15.7% | 14.5% |
| **Garden roses** | 52 | 11 | 11 | **74** | 70.3% | 14.9% | 14.9% |
| **Gardenias** | 54 | 12 | 11 | **77** | 70.1% | 15.6% | 14.3% |
| **Hibiscus** | 52 | 11 | 11 | **74** | 70.3% | 14.9% | 14.9% |
| **Hydrangeas** | 42 | 9 | 9 | **60** | 70.0% | 15.0% | 15.0% |
| **Lilies** | 56 | 12 | 13 | **81** | 69.1% | 14.8% | 16.0% |
| **Orchids** | 45 | 9 | 10 | **64** | 70.3% | 14.1% | 15.6% |
| **Peonies** | 52 | 11 | 12 | **75** | 69.3% | 14.7% | 16.0% |
| **Tulip** | 50 | 11 | 10 | **71** | 70.4% | 15.5% | 14.1% |
| **ยอดรวม (Total)** | **513** | **110** | **110** | **733** | **70.0%** | **15.0%** | **15.0%** |

---

## 4. แผนภูมิแสดงการกระจายตัว (Visual Distribution Charts)

### 📊 สัดส่วนและจำนวนภาพในแต่ละคลาสแยกตาม Split
![Split Distribution](./figures/split_distribution.png)

### 🥧 สัดส่วนภาพรวมของชุดข้อมูล (Train / Val / Test Proportions)
![Split Proportions Pie](./figures/split_proportions_pie.png)

---

## 5. โครงสร้าง Directory สำหรับนำไปใช้งาน (Dataset Directory Structure)

```
data/splits/
├── train/                  # 513 รูปภาพ
│   ├── bougainvillea/
│   ├── daisies/
│   ├── garden_roses/
│   ├── gardenias/
│   ├── hibiscus/
│   ├── hydrangeas/
│   ├── lilies/
│   ├── orchids/
│   ├── peonies/
│   └── tulip/
├── val/                    # 110 รูปภาพ
│   └── (10 หมวดหมู่ดอกไม้)
└── test/                   # 110 รูปภาพ
    └── (10 หมวดหมู่ดอกไม้)
```

---

## 6. ตัวอย่างการโหลดใช้งานกับ Frameworks ยอดนิยม

### TensorFlow / Keras:
```python
import tensorflow as tf

train_ds = tf.keras.utils.image_dataset_from_directory(
    "data/splits/train",
    image_size=(224, 224),
    batch_size=32,
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "data/splits/val",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "data/splits/test",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)
```

### PyTorch:
```python
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torchvision import transforms

train_set = ImageFolder("data/splits/train", transform=transforms.ToTensor())
val_set = ImageFolder("data/splits/val", transform=transforms.ToTensor())
test_set = ImageFolder("data/splits/test", transform=transforms.ToTensor())
```
