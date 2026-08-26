@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

echo ===============================================================================
echo          ?? FLOWER IMAGE DATASET - END-TO-END DATA PIPELINE ??
echo ===============================================================================
echo.

:: 0. Check Python environment
echo [STEP 0/4] Checking Python environment...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found. Please install Python 3.9+ and add it to PATH.
    pause
    exit /b 1
)
echo [OK] Python is available.
echo.

:: 0.1 Install / Verify Dependencies
echo [STEP 0.1] Installing and verifying dependencies from requirements.txt...
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install requirements. Please check your internet connection.
    pause
    exit /b 1
)
echo [OK] Dependencies verified.
echo.

:: 1. Step 1: Data Collection
echo ===============================================================================
echo [STEP 1/4] Data Collection from Kaggle API (src/download_data.py)
echo ===============================================================================
python src/download_data.py
if %errorlevel% neq 0 (
    echo [ERROR] Data collection failed. Please check your .env Kaggle API token.
    pause
    exit /b 1
)
echo.

:: 2. Step 2: Exploratory Data Analysis (EDA)
echo ===============================================================================
echo [STEP 2/4] Exploratory Data Analysis (src/eda.py)
echo ===============================================================================
python src/eda.py
if %errorlevel% neq 0 (
    echo [ERROR] EDA process failed.
    pause
    exit /b 1
)
echo.

:: 3. Step 3: Image Preprocessing
echo ===============================================================================
echo [STEP 3/4] Image Preprocessing (src/preprocess.py)
echo ===============================================================================
python src/preprocess.py
if %errorlevel% neq 0 (
    echo [ERROR] Image preprocessing failed.
    pause
    exit /b 1
)
echo.

:: 4. Step 4: Stratified Data Splitting
echo ===============================================================================
echo [STEP 4/4] Stratified Data Splitting (src/data_split.py)
echo ===============================================================================
python src/data_split.py
if %errorlevel% neq 0 (
    echo [ERROR] Data splitting failed.
    pause
    exit /b 1
)
echo.

:: Pipeline Completion Summary
echo ===============================================================================
echo                      ?? PIPELINE COMPLETED SUCCESSFULLY! ??
echo ===============================================================================
echo.
echo [SUMMARY OF ARTIFACTS]:
echo   1. Raw Dataset         : data\flowers\ (733 images)
echo   2. Preprocessed Data   : data\processed\ (224x224 px)
echo   3. Dataset Splits      : data\splits\ (Train: 513, Val: 110, Test: 110)
echo.
echo [GENERATED REPORTS]:
echo   - EDA Report           : reports\eda\EDA_REPORT.md
echo   - Preprocessing Report : reports\preprocessing\PREPROCESSING_REPORT.md
echo   - Data Split Report    : reports\datasplitting\DATA_SPLIT_REPORT.md
echo   - Full Project Report  : reports\PROJECT_REPORT.md
echo ===============================================================================
pause
