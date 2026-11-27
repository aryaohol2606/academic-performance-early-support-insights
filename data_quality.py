"""Validate source datasets and write normalized, reviewable working copies.

Source CSVs are read only. Outputs are written under ``cleaned_data`` and
``reports`` so the original inputs remain available for audit.
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
CLEAN_DIR = BASE_DIR / "cleaned_data"
REPORT_DIR = BASE_DIR / "reports"

FILES = {
    "students": "students.csv",
    "subjects": "subjects.csv",
    "marks": "marks.csv",
    "attendance": "attendance.csv",
    "engagement": "engagement.csv",
}
REQUIRED_COLUMNS = {
    "students": {"student_id", "student_name", "department", "semester"},
    "subjects": {"subject_id", "subject_name", "department", "credits"},
    "marks": {
        "student_id", "subject_id", "period", "assessment_type",
        "marks_obtained", "max_marks",
    },
    "attendance": {
        "student_id", "subject_id", "attended_classes", "total_classes",
    },
    "engagement": {
        "student_id", "subject_id", "assignments_submitted",
        "total_assignments", "quizzes_attempted", "total_quizzes",
    },
}


def add_issue(issues, dataset, check, count, examples=""):
    """Add a compact issue summary, omitting checks with no findings."""
    if count:
        issues.append({
            "dataset": dataset,
            "check": check,
            "count": int(count),
            "examples": str(examples),
        })


def main():
    frames = {}
    for name, filename in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")
        frame = pd.read_csv(path)
        missing_columns = REQUIRED_COLUMNS[name] - set(frame.columns)
        if missing_columns:
            raise ValueError(
                f"{filename} is missing required columns: "
                f"{', '.join(sorted(missing_columns))}"
            )
        frames[name] = frame

    issues = []
    cleaned = {name: frame.copy() for name, frame in frames.items()}

    # Normalize keys in working copies, and report values that changed.
    for name, frame in cleaned.items():
        for key in ("student_id", "subject_id"):
            if key not in frame:
                continue
            original = frame[key].astype("string")
            normalized = original.str.strip().str.upper()
            changed = original.fillna("") != normalized.fillna("")
            add_issue(
                issues, name, f"{key} normalized", changed.sum(),
                ", ".join(original[changed].dropna().astype(str).head(5)),
            )
            frame[key] = normalized

    students = cleaned["students"]
    subjects = cleaned["subjects"]
    student_ids = set(students["student_id"].dropna())
    subject_ids = set(subjects["subject_id"].dropna())

    # Keys should be unique in dimensions; student/subject observation keys
    # are checked separately from exact duplicate rows.
    for name, key in (("students", "student_id"), ("subjects", "subject_id")):
        frame = cleaned[name]
        duplicate_mask = frame.duplicated([key], keep=False)
        add_issue(
            issues, name, f"duplicate {key}", duplicate_mask.sum(),
            ", ".join(frame.loc[duplicate_mask, key].dropna().astype(str).unique()[:5]),
        )

    for name, frame in frames.items():
        original = cleaned[name]
        exact_dupes = original.duplicated(keep="first")
        add_issue(issues, name, "exact duplicate rows", exact_dupes.sum())
        # Exact duplicate rows are unambiguous repeats and can be removed from
        # the working copy; all other repeated keys remain visible for review.
        cleaned[name] = original.drop_duplicates().copy()
        frame = cleaned[name]
        if "student_id" in frame:
            invalid_format = ~frame["student_id"].str.fullmatch(r"S\d{3}", na=False)
            add_issue(
                issues, name, "student ID format", invalid_format.sum(),
                ", ".join(frame.loc[invalid_format, "student_id"].dropna().astype(str).unique()[:5]),
            )
            unknown = ~frame["student_id"].isin(student_ids)
            add_issue(
                issues, name, "unknown student references", unknown.sum(),
                ", ".join(frame.loc[unknown, "student_id"].dropna().astype(str).unique()[:5]),
            )
        if "subject_id" in frame:
            unknown = ~frame["subject_id"].isin(subject_ids)
            add_issue(
                issues, name, "unknown subject references", unknown.sum(),
                ", ".join(frame.loc[unknown, "subject_id"].dropna().astype(str).unique()[:5]),
            )

    marks = cleaned["marks"]
    missing_marks = marks["marks_obtained"].isna()
    add_issue(issues, "marks", "missing marks", missing_marks.sum())
    invalid_marks = (
        (marks["marks_obtained"] < 0)
        | (marks["marks_obtained"] > marks["max_marks"])
        | (marks["max_marks"] <= 0)
    ).fillna(False)
    add_issue(issues, "marks", "invalid score or maximum", invalid_marks.sum())
    marks.loc[invalid_marks, "marks_obtained"] = float("nan")
    invalid_max = marks["max_marks"] <= 0
    marks.loc[invalid_max, "max_marks"] = float("nan")
    mark_key = ["student_id", "subject_id", "period", "assessment_type"]
    key_dupes = marks.duplicated(mark_key, keep=False)
    add_issue(
        issues, "marks", "repeated assessment keys", key_dupes.sum(),
        ", ".join(marks.loc[key_dupes, "student_id"].astype(str).head(5)),
    )

    attendance = cleaned["attendance"]
    invalid_attendance = (
        (attendance["attended_classes"] < 0)
        | (attendance["total_classes"] <= 0)
        | (attendance["attended_classes"] > attendance["total_classes"])
    ).fillna(False)
    add_issue(issues, "attendance", "invalid attendance denominator/count", invalid_attendance.sum())
    attendance.loc[
        invalid_attendance, ["attended_classes", "total_classes"]
    ] = float("nan")
    attendance_key_dupes = attendance.duplicated(["student_id", "subject_id"], keep=False)
    add_issue(issues, "attendance", "repeated student-subject keys", attendance_key_dupes.sum())

    engagement = cleaned["engagement"]
    invalid_assignments = (
        (engagement["total_assignments"] <= 0)
        | (engagement["assignments_submitted"] < 0)
        | (engagement["assignments_submitted"] > engagement["total_assignments"])
    ).fillna(False)
    invalid_quizzes = (
        (engagement["total_quizzes"] <= 0)
        | (engagement["quizzes_attempted"] < 0)
        | (engagement["quizzes_attempted"] > engagement["total_quizzes"])
    ).fillna(False)
    invalid_engagement = invalid_assignments | invalid_quizzes
    add_issue(issues, "engagement", "invalid activity counts/denominators", invalid_engagement.sum())
    engagement.loc[invalid_assignments, ["assignments_submitted", "total_assignments"]] = float("nan")
    engagement.loc[invalid_quizzes, ["quizzes_attempted", "total_quizzes"]] = float("nan")
    engagement_key_dupes = engagement.duplicated(["student_id", "subject_id"], keep=False)
    add_issue(issues, "engagement", "repeated student-subject keys", engagement_key_dupes.sum())

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in cleaned.items():
        frame.to_csv(CLEAN_DIR / f"clean_{name}.csv", index=False)

    report = pd.DataFrame(issues, columns=["dataset", "check", "count", "examples"])
    report.to_csv(REPORT_DIR / "data_quality_report.csv", index=False)
    print(f"Wrote {len(cleaned)} normalized working datasets to {CLEAN_DIR}")
    print(f"Wrote data quality findings ({len(report)} nonzero checks) to {REPORT_DIR / 'data_quality_report.csv'}")
    if report.empty:
        print("No data quality issues found.")
    else:
        print(report[["dataset", "check", "count"]].to_string(index=False))


if __name__ == "__main__":
    main()
