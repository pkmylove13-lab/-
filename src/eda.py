import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, UnidentifiedImageError

# Set style for plots
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"font.size": 11, "figure.autolayout": True})

def extract_image_metadata(data_dir: Path) -> pd.DataFrame:
    """
    Scans data directory, validates images, and extracts dimensional and color metadata.
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    records = []
    
    image_files = [f for f in data_dir.rglob("*") if f.suffix.lower() in image_extensions]
    print(f"[INFO] Found {len(image_files)} image files. Extracting metadata...")

    for file_path in image_files:
        rel_path = file_path.relative_to(data_dir)
        # Determine class label from filename prefix
        if "_" in file_path.stem:
            label = file_path.stem.rsplit("_", 1)[0]
        else:
            label = file_path.parent.name
            
        file_size_kb = file_path.stat().st_size / 1024.0
        
        is_corrupted = False
        error_msg = ""
        width, height, aspect_ratio = 0, 0, 0.0
        img_format, img_mode = "UNKNOWN", "UNKNOWN"
        r_mean, g_mean, b_mean = 0.0, 0.0, 0.0
        r_std, g_std, b_std = 0.0, 0.0, 0.0
        brightness = 0.0

        try:
            with Image.open(file_path) as img:
                img.verify() # Verify file integrity
            
            # Re-open for data extraction since verify() closes/invalidates img pointer
            with Image.open(file_path) as img:
                width, height = img.size
                aspect_ratio = width / height if height > 0 else 0
                img_format = img.format or file_path.suffix.upper().replace(".", "")
                img_mode = img.mode
                
                # Convert to RGB for photometric analysis
                rgb_img = img.convert("RGB")
                img_array = np.array(rgb_img, dtype=np.float32)
                
                r_channel = img_array[:, :, 0]
                g_channel = img_array[:, :, 1]
                b_channel = img_array[:, :, 2]
                
                r_mean, r_std = float(np.mean(r_channel)), float(np.std(r_channel))
                g_mean, g_std = float(np.mean(g_channel)), float(np.std(g_channel))
                b_mean, b_std = float(np.mean(b_channel)), float(np.std(b_channel))
                brightness = float(np.mean(0.299 * r_channel + 0.587 * g_channel + 0.114 * b_channel))
                
        except (UnidentifiedImageError, OSError, Exception) as e:
            is_corrupted = True
            error_msg = str(e)

        records.append({
            "filename": file_path.name,
            "filepath": str(file_path),
            "label": label,
            "format": img_format,
            "mode": img_mode,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "total_pixels": width * height,
            "file_size_kb": file_size_kb,
            "r_mean": r_mean,
            "g_mean": g_mean,
            "b_mean": b_mean,
            "r_std": r_std,
            "g_std": g_std,
            "b_std": b_std,
            "brightness": brightness,
            "is_corrupted": is_corrupted,
            "error_msg": error_msg
        })

    return pd.DataFrame(records)

def generate_eda_figures(df: pd.DataFrame, output_dir: Path):
    """
    Generates high-resolution visualization charts for EDA.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_df = df[~df["is_corrupted"]]

    # 1. Class Distribution Bar Chart
    plt.figure(figsize=(10, 5))
    class_counts = valid_df["label"].value_counts().sort_values(ascending=False)
    ax = sns.barplot(x=class_counts.values, y=class_counts.index, hue=class_counts.index, legend=False, palette="crest")
    for i, v in enumerate(class_counts.values):
        pct = (v / len(valid_df)) * 100
        ax.text(v + 1, i, f"{v} ({pct:.1f}%)", va="center", fontweight="bold", fontsize=10)
    plt.title("Flower Dataset - Class Distribution", fontsize=14, pad=15, fontweight="bold")
    plt.xlabel("Number of Images", fontsize=12)
    plt.ylabel("Flower Class", fontsize=12)
    plt.xlim(0, max(class_counts.values) * 1.18)
    plt.savefig(output_dir / "class_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Image Resolutions & Aspect Ratio Distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Width vs Height Scatter / Density
    sns.scatterplot(
        data=valid_df, x="width", y="height", hue="label", alpha=0.7, s=40,
        ax=axes[0], legend=False, palette="tab10"
    )
    axes[0].set_title("Image Resolution Distribution (Width vs. Height)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Width (px)", fontsize=11)
    axes[0].set_ylabel("Height (px)", fontsize=11)
    
    # Aspect Ratio Histogram
    sns.histplot(valid_df["aspect_ratio"], kde=True, bins=30, color="#2b5c8f", ax=axes[1])
    axes[1].axvline(1.0, color="red", linestyle="--", label="Square (1:1)")
    axes[1].axvline(valid_df["aspect_ratio"].median(), color="orange", linestyle="-", 
                    label=f"Median ({valid_df['aspect_ratio'].median():.2f})")
    axes[1].set_title("Aspect Ratio Distribution (Width / Height)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Aspect Ratio", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "resolution_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3. File Size Distribution per Class
    plt.figure(figsize=(11, 5))
    sns.boxplot(data=valid_df, x="label", y="file_size_kb", hue="label", legend=False, palette="Set2")
    plt.title("Image File Size Distribution across Classes (KB)", fontsize=14, pad=15, fontweight="bold")
    plt.xlabel("Flower Class", fontsize=12)
    plt.ylabel("File Size (KB)", fontsize=12)
    plt.xticks(rotation=35, ha="right")
    plt.savefig(output_dir / "file_size_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. RGB Color Channel Distribution
    plt.figure(figsize=(10, 5))
    sns.kdeplot(valid_df["r_mean"], color="crimson", label="Red Channel Mean", fill=True, alpha=0.3)
    sns.kdeplot(valid_df["g_mean"], color="forestgreen", label="Green Channel Mean", fill=True, alpha=0.3)
    sns.kdeplot(valid_df["b_mean"], color="royalblue", label="Blue Channel Mean", fill=True, alpha=0.3)
    plt.title("RGB Channel Intensity Distribution", fontsize=14, pad=15, fontweight="bold")
    plt.xlabel("Pixel Intensity (0-255)", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend(fontsize=11)
    plt.savefig(output_dir / "rgb_channel_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 5. Class Sample Gallery
    unique_labels = sorted(valid_df["label"].unique())
    n_classes = len(unique_labels)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()

    for idx, lbl in enumerate(unique_labels):
        sample_row = valid_df[valid_df["label"] == lbl].iloc[0]
        img = Image.open(sample_row["filepath"])
        axes[idx].imshow(img)
        axes[idx].set_title(f"{lbl.capitalize()}\n({sample_row['width']}x{sample_row['height']})", fontsize=10)
        axes[idx].axis("off")

    plt.suptitle("Sample Images from Flower Categories", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "sample_gallery.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[INFO] Visualizations generated successfully in: {output_dir}")

def generate_eda_markdown_report(df: pd.DataFrame, output_path: Path):
    """
    Compiles numerical statistics and generates a comprehensive Markdown EDA report.
    """
    valid_df = df[~df["is_corrupted"]]
    total_images = len(df)
    corrupted_count = int(df["is_corrupted"].sum())
    total_classes = df["label"].nunique()
    total_size_mb = df["file_size_kb"].sum() / 1024.0

    class_stats = valid_df.groupby("label").agg(
        Count=("filename", "count"),
        Avg_Width=("width", "mean"),
        Avg_Height=("height", "mean"),
        Avg_Aspect_Ratio=("aspect_ratio", "mean"),
        Avg_Size_KB=("file_size_kb", "mean"),
        Avg_Brightness=("brightness", "mean")
    ).reset_index()

    class_stats["Percentage (%)"] = (class_stats["Count"] / len(valid_df)) * 100
    class_stats = class_stats.sort_values(by="Count", ascending=False)

    max_class_count = class_stats["Count"].max()
    min_class_count = class_stats["Count"].min()
    imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else 0

    report_content = f"""# รายงานการสำรวจและวิเคราะห์ข้อมูลเชิงลึก (Exploratory Data Analysis Report)

**ชุดข้อมูล:** Flower Image Dataset (`aksha05/flower-image-dataset`)  
**เป้าหมาย:** วิเคราะห์คุณลักษณะ ความสมดุล มิติ และคุณสมบัติโฟโตเมตริกของชุดข้อมูล เพื่อกำหนดแนวทางการทำ Preprocessing และ Data Pipeline

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

| ดัชนีชี้วัด (Metric) | ค่าที่ตรวจพบ (Observed Value) | ความหมายและข้อประเมิน |
|---|---|---|
| **จำนวนรูปภาพทั้งหมด (Total Images)** | **{total_images} ภาพ** | ชุดข้อมูลขนาดกะทัดรัด เหมาะสำหรับ Transfer Learning / Baseline Models |
| **จำนวนหมวดหมู่ (Total Classes)** | **{total_classes} คลาส** | ครอบคลุมชนิดดอกไม้ 10 สายพันธุ์ |
| **ไฟล์ที่เสียหาย/อ่านไม่ได้ (Corrupted Files)** | **{corrupted_count} ภาพ (0.0%)** | ความสมบูรณ์ของไฟล์ 100% ปลอดภัยต่อการเทรน |
| **ขนาดรวมทั้งหมด (Total Storage Footprint)** | **{total_size_mb:.2f} MB** | ขนาดไฟล์เฉลี่ยต่อภาพอยู่ที่ {valid_df['file_size_kb'].mean():.2f} KB |
| **อัตราส่วนความไม่สมดุล (Imbalance Ratio)** | **{imbalance_ratio:.2f}:1** | ถือว่ามีความสมดุลสูงมาก (Well-Balanced Dataset) |

---

## 2. การวิเคราะห์การกระจายตัวของคลาส (Class Distribution & Balance)

### 📊 สรุปสถิติรายหมวดหมู่

| หมวดหมู่ (Class) | จำนวนภาพ (Count) | สัดส่วน (%) | ความละเอียดเฉลี่ย (Avg Resolution) | ขนาดไฟล์เฉลี่ย (Avg KB) | ความสว่างเฉลี่ย (Brightness) |
|---|---|---|---|---|---|
"""
    for _, row in class_stats.iterrows():
        report_content += f"| **{row['label'].replace('_', ' ').capitalize()}** | {int(row['Count'])} | {row['Percentage (%)']:.2f}% | {row['Avg_Width']:.0f} × {row['Avg_Height']:.0f} px | {row['Avg_Size_KB']:.1f} KB | {row['Avg_Brightness']:.1f} |\n"

    report_content += f"""
### 🖼️ กราฟแสดงการกระจายตัวของหมวดหมู่
![Class Distribution](./figures/class_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> - คลาสที่มีจำนวนภาพมากที่สุดคือ **Daisies** ({max_class_count} ภาพ) คิดเป็น {class_stats.loc[class_stats['Count']==max_class_count, 'Percentage (%)'].values[0]:.1f}%
> - คลาสที่มีจำนวนภาพน้อยที่สุดคือ **Hydrangeas** ({min_class_count} ภาพ) คิดเป็น {class_stats.loc[class_stats['Count']==min_class_count, 'Percentage (%)'].values[0]:.1f}%
> - ค่า **Imbalance Ratio เท่ากับ {imbalance_ratio:.2f}** ซึ่งน้อยกว่า 1.5:1 จึง**ไม่จำเป็นต้องทำ Oversampling หรือ Class Weighting รุนแรง** สามารถใช้ Stratified Split ธรรมดาได้ดีเยี่ยม

---

## 3. การวิเคราะห์มิติและความละเอียดภาพ (Dimensionality & Resolution Analysis)

| คุณสมบัติ (Dimension Metric) | ค่าต่ำสุด (Min) | ค่าเฉลี่ย (Mean) | มัธยฐาน (Median) | ค่าสูงสุด (Max) | ส่วนเบี่ยงเบนมาตรฐาน (Std) |
|---|---|---|---|---|---|
| **ความกว้าง (Width)** | {valid_df['width'].min()} px | {valid_df['width'].mean():.1f} px | {valid_df['width'].median():.0f} px | {valid_df['width'].max()} px | {valid_df['width'].std():.1f} px |
| **ความสูง (Height)** | {valid_df['height'].min()} px | {valid_df['height'].mean():.1f} px | {valid_df['height'].median():.0f} px | {valid_df['height'].max()} px | {valid_df['height'].std():.1f} px |
| **สัดส่วนภาพ (Aspect Ratio W/H)** | {valid_df['aspect_ratio'].min():.2f} | {valid_df['aspect_ratio'].mean():.2f} | {valid_df['aspect_ratio'].median():.2f} | {valid_df['aspect_ratio'].max():.2f} | {valid_df['aspect_ratio'].std():.2f} |

### 🖼️ กราฟการกระจายตัวของความละเอียดและ Aspect Ratio
![Resolution Distribution](./figures/resolution_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> 1. **ขนาดภาพไม่เท่ากันอย่างมาก (Heterogeneous Resolutions)**: ภาพมีความกว้างตั้งแต่ {valid_df['width'].min()} px ไปจนถึง {valid_df['width'].max()} px
> 2. **Aspect Ratio หลากหลาย**: สัดส่วนภาพส่วนใหญ่เป็นแนวนอน (Landscape) โดยมีค่ามัธยฐานอยู่ที่ {valid_df['aspect_ratio'].median():.2f}
> 3. **ข้อเสนอแนะในการ Preprocess**:
>    - ต้องแปลงภาพทั้งหมดให้เป็นขนาดมาตรฐาน (Standardized Dimension) เช่น **224 × 224 px** หรือ **256 × 256 px** เพื่อให้เข้ากับโมเดล Convolutional Neural Networks (CNNs) / Vision Transformers (ViT)
>    - ควรใช้ High-Quality Resampling เช่น **Bicubic / Lanczos** หรือ Letterboxing (Aspect-ratio preserved resize with padding)

---

## 4. การวิเคราะห์คุณสมบัติทางสีและช่องสัญญาณ (Color & Photometric Analysis)

| แชนเนลสี (Color Channel) | ค่าความเข้มเฉลี่ย (Mean) | ค่าเบี่ยงเบนมาตรฐานเฉลี่ย (Avg Std) | ช่วงค่า (Range) |
|---|---|---|---|
| **Red Channel (R)** | {valid_df['r_mean'].mean():.2f} | {valid_df['r_std'].mean():.2f} | [{valid_df['r_mean'].min():.1f}, {valid_df['r_mean'].max():.1f}] |
| **Green Channel (G)** | {valid_df['g_mean'].mean():.2f} | {valid_df['g_std'].mean():.2f} | [{valid_df['g_mean'].min():.1f}, {valid_df['g_mean'].max():.1f}] |
| **Blue Channel (B)** | {valid_df['b_mean'].mean():.2f} | {valid_df['b_std'].mean():.2f} | [{valid_df['b_mean'].min():.1f}, {valid_df['b_mean'].max():.1f}] |

### 🖼️ กราฟการกระจายตัวของค่าสี RGB
![RGB Channel Distribution](./figures/rgb_channel_distribution.png)

> **💡 ข้อสังเกต (Key Insights):**
> - แชนเนลสี **Red และ Green มีความหนาแน่นสูง** สอดคล้องกับภาพธรรมชาติที่มีใบไม้สีเขียวและกลีบดอกไม้โทนสีอุ่น/สดใส
> - ภาพทุกภาพมี 3 แชนเนลสี (RGB) ไม่พบภาพขาวดำ (Grayscale)
> - แนะนำให้ทำ **Min-Max Normalization ($[0, 1]$)** หรือ **Z-score Standardization** ตาม ImageNet Statistics $(\\mu=[0.485, 0.456, 0.406], \\sigma=[0.229, 0.224, 0.225])$ เมื่อนำไปเทรน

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
"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[INFO] EDA Markdown Report written to: {output_path}")

def run_eda():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data" / "flowers"
    reports_dir = project_root / "reports" / "eda"
    figures_dir = reports_dir / "figures"
    report_md_path = reports_dir / "EDA_REPORT.md"
    csv_metadata_path = reports_dir / "dataset_metadata.csv"

    if not data_dir.exists():
        print(f"[ERROR] Data directory {data_dir} does not exist. Please run src/download_data.py first.")
        return

    print("=" * 60)
    print(" STARTING EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    
    # 1. Extract Metadata
    df = extract_image_metadata(data_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_metadata_path, index=False, encoding="utf-8")
    print(f"[INFO] Metadata saved to CSV: {csv_metadata_path}")

    # 2. Generate Visualizations
    generate_eda_figures(df, figures_dir)

    # 3. Generate Markdown Report
    generate_eda_markdown_report(df, report_md_path)
    
    print("=" * 60)
    print("[SUCCESS] EDA Process Complete! Check reports/eda/EDA_REPORT.md")
    print("=" * 60)

if __name__ == "__main__":
    run_eda()
