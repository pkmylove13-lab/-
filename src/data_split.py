import os
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

def is_already_split(source_dir: Path) -> bool:
    """
    Checks whether the source directory already contains train/val/test subdirectories.
    """
    subdirs = {p.name.lower() for p in source_dir.iterdir() if p.is_dir()}
    return bool({"train", "val", "test"}.intersection(subdirs))

def split_dataset(
    source_dir: Path,
    output_dir: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Performs stratified data splitting into train, validation, and test sets.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    
    # Collect all image files and their respective class labels
    samples = []
    for class_folder in source_dir.iterdir():
        if class_folder.is_dir() and not class_folder.name.startswith("."):
            class_name = class_folder.name
            images = [f for f in class_folder.glob("*") if f.suffix.lower() in image_extensions]
            for img in images:
                samples.append({
                    "src_path": str(img),
                    "filename": img.name,
                    "class": class_name
                })

    df = pd.DataFrame(samples)
    if df.empty:
        raise ValueError(f"No image files found in {source_dir}")

    print(f"[INFO] Total images to split: {len(df)} across {df['class'].nunique()} classes.")

    # 1. First split: Separate Train from Temp (Val + Test)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["class"],
        random_state=random_seed
    )

    # 2. Second split: Separate Val from Test proportionally
    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        stratify=temp_df["class"],
        random_state=random_seed
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    # 3. Copy files to destination structured folders
    for split_name in ["train", "val", "test"]:
        split_subset = combined_df[combined_df["split"] == split_name]
        for _, row in split_subset.iterrows():
            dest_folder = output_dir / split_name / row["class"]
            dest_folder.mkdir(parents=True, exist_ok=True)
            dest_file = dest_folder / row["filename"]
            shutil.copy2(row["src_path"], dest_file)
            row["dest_path"] = str(dest_file)

    # 4. Leakage & Disjointness Verification
    train_files = set(train_df["filename"])
    val_files = set(val_df["filename"])
    test_files = set(test_df["filename"])

    assert len(train_files.intersection(val_files)) == 0, "[ERROR] Data leakage between Train and Val!"
    assert len(train_files.intersection(test_files)) == 0, "[ERROR] Data leakage between Train and Test!"
    assert len(val_files.intersection(test_files)) == 0, "[ERROR] Data leakage between Val and Test!"
    print("[INFO] Data Integrity Check Passed: Zero data leakage between sets.")

    return combined_df

def generate_split_figures(df: pd.DataFrame, output_dir: Path):
    """
    Generates distribution and comparison plots for data splits.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class distribution grouped bar chart across splits
    plt.figure(figsize=(12, 6))
    split_order = ["train", "val", "test"]
    split_palette = {"train": "#2b5c8f", "val": "#e6550d", "test": "#31a354"}

    class_split_counts = df.groupby(["class", "split"]).size().reset_index(name="count")
    ax = sns.barplot(
        data=class_split_counts,
        x="class",
        y="count",
        hue="split",
        hue_order=split_order,
        palette=split_palette
    )
    plt.title("Stratified Class Distribution across Train / Val / Test Splits", fontsize=14, pad=15, fontweight="bold")
    plt.xlabel("Flower Class", fontsize=12)
    plt.ylabel("Number of Images", fontsize=12)
    plt.xticks(rotation=35, ha="right")
    plt.legend(title="Dataset Split", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_dir / "split_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Overall Proportion Pie Chart
    plt.figure(figsize=(6, 6))
    split_totals = df["split"].value_counts()[split_order]
    colors = [split_palette[s] for s in split_order]
    plt.pie(
        split_totals.values,
        labels=[f"{s.capitalize()} ({v} images)" for s, v in zip(split_order, split_totals.values)],
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        textprops={"fontsize": 11, "fontweight": "bold"}
    )
    plt.title("Overall Dataset Split Proportions", fontsize=14, pad=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "split_proportions_pie.png", dpi=300, bbox_inches="tight")
    plt.close()

def generate_split_markdown_report(df: pd.DataFrame, output_path: Path, ratios: dict, seed: int):
    """
    Generates a comprehensive Markdown report documenting dataset splitting.
    """
    total_images = len(df)
    train_count = len(df[df["split"] == "train"])
    val_count = len(df[df["split"] == "val"])
    test_count = len(df[df["split"] == "test"])

    split_matrix = pd.crosstab(df["class"], df["split"])[["train", "val", "test"]]
    split_matrix["Total"] = split_matrix.sum(axis=1)
    split_matrix["Train %"] = (split_matrix["train"] / split_matrix["Total"]) * 100
    split_matrix["Val %"] = (split_matrix["val"] / split_matrix["Total"]) * 100
    split_matrix["Test %"] = (split_matrix["test"] / split_matrix["Total"]) * 100

    report_content = f"""# รายงานการแบ่งชุดข้อมูล (Data Splitting Report)

**ชุดข้อมูล:** Preprocessed Flower Image Dataset (224 × 224 px)  
**เป้าหมาย:** แบ่งชุดข้อมูลออกเป็น Training, Validation และ Test Sets ตามหลักการ Machine Learning สากลโดยใช้เทคนิค Stratified Splitting เพื่อป้องกัน Data Leakage และรักษาอัตราส่วนการกระจายตัวของคลาสอย่างแม่นยำ

---

## 1. บทสรุปการแบ่งชุดข้อมูล (Data Splitting Summary)

| ชุดข้อมูล (Split Set) | สัดส่วนเป้าหมาย (Target Ratio) | จำนวนรูปภาพจริง (Sample Count) | สัดส่วนจริง (%) | วัตถุประสงค์การใช้งาน (Usage Purpose) |
|---|---|---|---|---|
| **Training Set (ชุดฝึกสอน)** | **{ratios['train']*100:.0f}%** | **{train_count} ภาพ** | **{(train_count/total_images)*100:.2f}%** | ใช้สำหรับ Train Model Parameters และ Feature Learning |
| **Validation Set (ชุดประเมินผลระหว่างเทรน)** | **{ratios['val']*100:.0f}%** | **{val_count} ภาพ** | **{(val_count/total_images)*100:.2f}%** | ใช้สำหรับ Hyperparameter Tuning และ Early Stopping |
| **Test Set (ชุดทดสอบอิสระ)** | **{ratios['test']*100:.0f}%** | **{test_count} ภาพ** | **{(test_count/total_images)*100:.2f}%** | ใช้สำหรับประเมิน Final Generalization Metrics แบบ Blind Test |
| **รวมทั้งหมด (Total)** | **100%** | **{total_images} ภาพ** | **100.0%** | ปราศจาก Data Leakage ($Train \\cap Val \\cap Test = \\emptyset$) |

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
   - กำหนดค่าสุ่มตายตัว `random_state = {seed}` ทำให้สามารถสร้างชุดข้อมูลเดิมได้อย่างแม่นยำทุกครั้ง
3. **Strict Disjoint Partitioning (การแยกชุดข้อมูลเด็ดขาด)**:
   - ตรวจสอบและยืนยันด้วย Automated Assertions ว่าไม่มีรูปภาพใดปรากฏซ้ำข้ามเซ็ต ป้องกัน **Data Snooping / Information Leakage**

---

## 3. ตารางแจกแจงจำนวนภาพรายคลาส (Per-Class Stratification Matrix)

| หมวดหมู่ (Class) | Train (ภาพ) | Val (ภาพ) | Test (ภาพ) | รวม (Total) | Train % | Val % | Test % |
|---|---|---|---|---|---|---|---|
"""
    for cls_name, row in split_matrix.iterrows():
        report_content += f"| **{cls_name.replace('_', ' ').capitalize()}** | {int(row['train'])} | {int(row['val'])} | {int(row['test'])} | **{int(row['Total'])}** | {row['Train %']:.1f}% | {row['Val %']:.1f}% | {row['Test %']:.1f}% |\n"

    report_content += f"""| **ยอดรวม (Total)** | **{train_count}** | **{val_count}** | **{test_count}** | **{total_images}** | **{(train_count/total_images)*100:.1f}%** | **{(val_count/total_images)*100:.1f}%** | **{(test_count/total_images)*100:.1f}%** |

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
├── train/                  # {train_count} รูปภาพ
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
├── val/                    # {val_count} รูปภาพ
│   └── (10 หมวดหมู่ดอกไม้)
└── test/                   # {test_count} รูปภาพ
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
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[INFO] Data Split Markdown Report written to: {output_path}")

def run_datasplitting(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    project_root = Path(__file__).resolve().parent.parent
    source_dir = project_root / "data" / "processed"
    if not source_dir.exists() or not any(source_dir.iterdir()):
        source_dir = project_root / "data" / "flowers"

    splits_dir = project_root / "data" / "splits"
    reports_dir = project_root / "reports" / "datasplitting"
    figures_dir = reports_dir / "figures"
    report_md_path = reports_dir / "DATA_SPLIT_REPORT.md"
    csv_metadata_path = reports_dir / "split_metadata.csv"

    print("=" * 60)
    print(" STARTING STRATIFIED DATA SPLITTING PIPELINE")
    print("=" * 60)

    # Check if dataset is already pre-split
    if is_already_split(source_dir):
        print("[INFO] Dataset is already split into train/val/test directories. No further splitting required.")
        return

    print(f"[INFO] Source Directory  : {source_dir}")
    print(f"[INFO] Target Splits Dir : {splits_dir}")
    print(f"[INFO] Split Ratios      : Train={train_ratio*100:.0f}%, Val={val_ratio*100:.0f}%, Test={test_ratio*100:.0f}%")
    print(f"[INFO] Random Seed       : {random_seed} (Reproducible)")

    # Execute Stratified Split
    df_splits = split_dataset(
        source_dir=source_dir,
        output_dir=splits_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    df_splits.to_csv(csv_metadata_path, index=False, encoding="utf-8")
    print(f"[INFO] Split metadata saved to: {csv_metadata_path}")

    # Generate Visualizations
    generate_split_figures(df_splits, figures_dir)

    # Generate Markdown Report
    generate_split_markdown_report(
        df_splits,
        report_md_path,
        {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        random_seed
    )

    print("=" * 60)
    print("[SUCCESS] Data Splitting Complete! Check reports/datasplitting/DATA_SPLIT_REPORT.md")
    print("=" * 60)

if __name__ == "__main__":
    run_datasplitting(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_seed=42)
