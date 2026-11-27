
import pandas as pd
from pathlib import Path

# Locate datasets folder
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"

# Load datasets
marks = pd.read_csv(DATA_DIR / "marks.csv")
attendance = pd.read_csv(DATA_DIR / "attendance.csv")

print("Datasets loaded successfully!")

# 1. Check missing marks

missing_marks = marks["marks_obtained"].isnull().sum()

print("\nMissing Marks:", missing_marks)

# 2. Check duplicate records

duplicate_records = marks.duplicated().sum()

print("Duplicate Records:", duplicate_records)
# 3. Check invalid marks

invalid_marks = marks[
    (marks["marks_obtained"] < 0) |
    (marks["marks_obtained"] > marks["max_marks"])
]

print("\nInvalid Marks:")
print(invalid_marks)

print("Total Invalid Marks:", len(invalid_marks))

# 4. Check inconsistent student IDs

invalid_ids = marks[
    ~marks["student_id"].str.match(r"^S\d{3}$")
]

print("\nInconsistent Student IDs:")
print(invalid_ids[["student_id"]].drop_duplicates())

print("Total inconsistent IDs:", len(invalid_ids))

# 5. Check invalid attendance

invalid_attendance = attendance[
    (attendance["attended_classes"] < 0) |
    (attendance["total_classes"] <= 0) |
    (attendance["attended_classes"] > attendance["total_classes"])
]

print("\nInvalid Attendance:")
print(invalid_attendance)

print("Total invalid attendance:", len(invalid_attendance))