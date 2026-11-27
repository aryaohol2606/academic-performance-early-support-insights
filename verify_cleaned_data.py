import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "cleaned_data"

# Load cleaned datasets
marks = pd.read_csv(CLEAN_DIR / "clean_marks.csv")
attendance = pd.read_csv(CLEAN_DIR / "clean_attendance.csv")

print("Cleaned datasets loaded successfully!")

print("\n========== CLEANED DATASET SIZES ==========")

print("Marks:", marks.shape)
print("Attendance:", attendance.shape)

print("\n========== FINAL DATA QUALITY CHECK ==========")

print("Duplicate marks:", marks.duplicated().sum())

print("Missing marks:", marks["marks_obtained"].isnull().sum())

print(
    "Invalid marks:",
    (
        (marks["marks_obtained"] < 0) |
        (marks["marks_obtained"] > marks["max_marks"])
    ).sum()
)

print(
    "Invalid attendance:",
    (
        (attendance["attended_classes"] < 0) |
        (attendance["total_classes"] <= 0) |
        (attendance["attended_classes"] >
         attendance["total_classes"])
    ).sum()
)