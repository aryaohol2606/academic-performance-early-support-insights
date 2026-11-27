"""Validate source CSVs and save normalized working copies.

The files in ``datasets`` are only read. Cleaned copies and the quality report
are written to ``cleaned_data`` and ``reports`` respectively.
"""

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
CLEAN_DIR = BASE_DIR / "cleaned_data"
REPORT_DIR = BASE_DIR / "reports"

DATASETS = {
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
NUMERIC_COLUMNS = {
    "students": ["semester"],
    "subjects": ["credits"],
    "marks": ["marks_obtained", "max_marks"],
    "attendance": ["attended_classes", "total_classes"],
    "engagement": [
        "assignments_submitted", "total_assignments",
        "quizzes_attempted", "total_quizzes",
    ],
}


def add_issue(issues, dataset, check, count, examples=""):
    """Store nonzero issue counts in the report."""
    if count:
        issues.append({
            "dataset": dataset,
            "check": check,
            "count": int(count),
            "examples": str(examples),
        })


def load_source_data():
    """Read and validate source schemas; never write to the source files."""
    frames = {}
    for name, filename in DATASETS.items():
        path = DATA_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset not found: {path}")
        frame = pd.read_csv(path)
        missing = REQUIRED_COLUMNS[name] - set(frame.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required columns: "
                f"{', '.join(sorted(missing))}"
            )
        frames[name] = frame.copy()
    return frames


def convert_numeric_columns(frames, issues):
    """Coerce numeric fields before any validation and report bad text values."""
    for name, columns in NUMERIC_COLUMNS.items():
        frame = frames[name]
        for column in columns:
            source = frame[column]
            converted = pd.to_numeric(source, errors="coerce")
            invalid_text = source.notna() & converted.isna()
            add_issue(
                issues, name, f"non-numeric {column}", invalid_text.sum(),
                ", ".join(source[invalid_text].astype(str).head(5)),
            )
            frame[column] = converted


def normalize_identifiers(frames, issues):
    """Trim and uppercase IDs on working copies and report changed entries."""
    for name, frame in frames.items():
        for column in ("student_id", "subject_id"):
            if column not in frame.columns:
                continue
            source = frame[column].astype("string")
            normalized = source.str.strip().str.upper()
            changed = source.fillna("") != normalized.fillna("")
            add_issue(
                issues, name, f"{column} normalized", changed.sum(),
                ", ".join(source[changed].dropna().astype(str).head(5)),
            )
            frame[column] = normalized


def validate_references_and_duplicates(frames, issues):
    """Check dimension keys, exact repeats, and foreign-key references."""
    student_ids = set(frames["students"]["student_id"].dropna())
    subject_ids = set(frames["subjects"]["subject_id"].dropna())

    for name, key in (("students", "student_id"), ("subjects", "subject_id")):
        frame = frames[name]
        repeated = frame.duplicated([key], keep=False)
        add_issue(
            issues, name, f"duplicate {key}", repeated.sum(),
            ", ".join(frame.loc[repeated, key].dropna().astype(str).unique()[:5]),
        )

    for name, frame in frames.items():
        exact_duplicates = frame.duplicated(keep="first")
        add_issue(issues, name, "exact duplicate rows", exact_duplicates.sum())
        # Only identical rows are removed automatically. Conflicting records
        # with the same business key remain in the output for human review.
        frames[name] = frame.drop_duplicates().copy()
        frame = frames[name]

        if "student_id" in frame:
            malformed = ~frame["student_id"].str.fullmatch(r"S\d{3}", na=False)
            add_issue(
                issues, name, "student ID format", malformed.sum(),
                ", ".join(frame.loc[malformed, "student_id"].dropna().astype(str).unique()[:5]),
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


def clean_assessments(frames, issues):
    marks = frames["marks"]
    add_issue(issues, "marks", "missing marks", marks["marks_obtained"].isna().sum())
    invalid = (
        (marks["max_marks"] <= 0)
        | (marks["marks_obtained"] < 0)
        | (marks["marks_obtained"] > marks["max_marks"])
    ).fillna(False)
    add_issue(issues, "marks", "invalid score or maximum", invalid.sum())
    marks.loc[invalid, "marks_obtained"] = float("nan")
    marks.loc[marks["max_marks"] <= 0, "max_marks"] = float("nan")

    key = ["student_id", "subject_id", "period", "assessment_type"]
    repeated = marks.duplicated(key, keep=False)
    add_issue(
        issues, "marks", "repeated assessment keys", repeated.sum(),
        ", ".join(marks.loc[repeated, "student_id"].astype(str).head(5)),
    )


def clean_attendance(frames, issues):
    attendance = frames["attendance"]
    invalid = (
        (attendance["attended_classes"] < 0)
        | (attendance["total_classes"] <= 0)
        | (attendance["attended_classes"] > attendance["total_classes"])
    ).fillna(False)
    add_issue(issues, "attendance", "invalid attendance denominator/count", invalid.sum())
    attendance.loc[invalid, ["attended_classes", "total_classes"]] = float("nan")

    repeated = attendance.duplicated(["student_id", "subject_id"], keep=False)
    add_issue(issues, "attendance", "repeated student-subject keys", repeated.sum())


def clean_engagement(frames, issues):
    engagement = frames["engagement"]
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
    add_issue(
        issues, "engagement", "invalid activity counts/denominators",
        (invalid_assignments | invalid_quizzes).sum(),
    )
    engagement.loc[
        invalid_assignments, ["assignments_submitted", "total_assignments"]
    ] = float("nan")
    engagement.loc[
        invalid_quizzes, ["quizzes_attempted", "total_quizzes"]
    ] = float("nan")

    repeated = engagement.duplicated(["student_id", "subject_id"], keep=False)
    add_issue(issues, "engagement", "repeated student-subject keys", repeated.sum())


def main():
    frames = load_source_data()
    issues = []

    convert_numeric_columns(frames, issues)
    normalize_identifiers(frames, issues)
    validate_references_and_duplicates(frames, issues)
    clean_assessments(frames, issues)
    clean_attendance(frames, issues)
    clean_engagement(frames, issues)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(CLEAN_DIR / f"clean_{name}.csv", index=False)

    report = pd.DataFrame(issues, columns=["dataset", "check", "count", "examples"])
    report.to_csv(REPORT_DIR / "data_quality_report.csv", index=False)
    print(f"Saved {len(frames)} cleaned datasets to: {CLEAN_DIR}")
    print(f"Saved {len(report)} nonzero data quality findings to: "
          f"{REPORT_DIR / 'data_quality_report.csv'}")
    if report.empty:
        print("No data quality issues found.")
    else:
        print(report[["dataset", "check", "count"]].to_string(index=False))


if __name__ == "__main__":
    main()
