
import pandas as pd
import numpy as np
import random
from pathlib import Path

# Reproducible synthetic data
random.seed(42)
np.random.seed(42)

# Project dataset folder
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
DATA_DIR.mkdir(exist_ok=True)

# --------------------------------
# 1. STUDENT DATA
# --------------------------------

students = pd.DataFrame({
    "student_id": [f"S{i:03d}" for i in range(101, 201)],
    "student_name": [f"Student_{i}" for i in range(101, 201)],
    "department": ["AI & DS"] * 100,
    "semester": [5] * 100
})

students.to_csv(DATA_DIR / "students.csv", index=False)


# --------------------------------
# 2. SUBJECT DATA
# --------------------------------

subjects = pd.DataFrame({
    "subject_id": ["SUB01", "SUB02", "SUB03", "SUB04", "SUB05"],
    "subject_name": [
        "Python Programming",
        "Database Management",
        "Machine Learning",
        "Statistics",
        "Data Structures"
    ],
    "department": ["AI & DS"] * 5,
    "credits": [4, 3, 4, 3, 4]
})

subjects.to_csv(DATA_DIR / "subjects.csv", index=False)


# --------------------------------
# 3. MARKS DATA
# --------------------------------

marks = []

for student in students["student_id"]:
    for subject in subjects["subject_id"]:
        for period in ["Midterm", "Endterm"]:
            for assessment, maximum in [
                ("Quiz", 20),
                ("Exam", 100)
            ]:

                score = random.randint(
                    int(maximum * 0.25),
                    maximum
                )

                marks.append({
                    "student_id": student,
                    "subject_id": subject,
                    "period": period,
                    "assessment_type": assessment,
                    "marks_obtained": score,
                    "max_marks": maximum
                })

marks = pd.DataFrame(marks)

# Introduce missing marks
missing_indices = random.sample(
    list(marks.index), 10
)

marks.loc[missing_indices, "marks_obtained"] = np.nan

# Introduce invalid marks
invalid_indices = random.sample(
    list(marks.index), 3
)

marks.loc[invalid_indices, "marks_obtained"] = (
    marks.loc[invalid_indices, "max_marks"] + 10
)

# Introduce inconsistent student IDs
for index in random.sample(list(marks.index), 12):
    marks.loc[index, "student_id"] = (
        marks.loc[index, "student_id"].lower()
    )

# Introduce duplicate records
duplicates = marks.sample(5, random_state=42)
marks = pd.concat([marks, duplicates], ignore_index=True)

marks.to_csv(DATA_DIR / "marks.csv", index=False)


# --------------------------------
# 4. ATTENDANCE DATA
# --------------------------------

attendance = []

for student in students["student_id"]:
    for subject in subjects["subject_id"]:

        total_classes = random.randint(35, 50)
        attended_classes = random.randint(15, total_classes)

        attendance.append({
            "student_id": student,
            "subject_id": subject,
            "attended_classes": attended_classes,
            "total_classes": total_classes
        })

attendance = pd.DataFrame(attendance)

# Introduce invalid attendance denominators
attendance.loc[0, "attended_classes"] = 55
attendance.loc[0, "total_classes"] = 40

attendance.to_csv(DATA_DIR / "attendance.csv", index=False)


# --------------------------------
# 5. ENGAGEMENT DATA
# --------------------------------

engagement = []

for student in students["student_id"]:
    for subject in subjects["subject_id"]:

        engagement.append({
            "student_id": student,
            "subject_id": subject,
            "assignments_submitted": random.randint(0, 10),
            "total_assignments": 10,
            "quizzes_attempted": random.randint(0, 8),
            "total_quizzes": 8
        })

engagement = pd.DataFrame(engagement)

engagement.to_csv(DATA_DIR / "engagement.csv", index=False)


# --------------------------------
# FINAL MESSAGE
# --------------------------------

print("Academic datasets generated successfully!")

print("\nGenerated files:")

for file in DATA_DIR.glob("*.csv"):
    print(file.name)

print("\nTotal students:", len(students))
print("Total subjects:", len(subjects))
print("Total marks records:", len(marks))
print("Total attendance records:", len(attendance))
print("Total engagement records:", len(engagement))
