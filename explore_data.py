

import pandas as pd
from pathlib import Path

# Locate datasets folder
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

# Read all datasets
students = pd.read_csv(DATA_DIR / "students.csv")
subjects = pd.read_csv(DATA_DIR / "subjects.csv")
marks = pd.read_csv(DATA_DIR / "marks.csv")
attendance = pd.read_csv(DATA_DIR / "attendance.csv")
engagement = pd.read_csv(DATA_DIR / "engagement.csv")


# 1. Display dataset sizes

print("========== DATASET SIZES ==========")

print("Students:", students.shape)
print("Subjects:", subjects.shape)
print("Marks:", marks.shape)
print("Attendance:", attendance.shape)
print("Engagement:", engagement.shape)


# 2. Display first five records

print("\n========== MARKS DATA ==========")

print(marks.head())


# 3. Check missing values

print("\n========== MISSING VALUES ==========")

print(marks.isnull().sum())


# 4. Check duplicate records

print("\n========== DUPLICATE RECORDS ==========")

print(marks.duplicated().sum())


# 5. Check column data types

print("\n========== DATA TYPES ==========")

print(marks.dtypes)


# 6. Statistical summary

print("\n========== MARKS SUMMARY ==========")

print(marks.describe())

