"""Create subject-level performance, attendance, and engagement reports."""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "cleaned_data"
REPORT_DIR = BASE_DIR / "reports"
PASS_THRESHOLD_PERCENT = 40.0


def load_cleaned_csv(filename, required_columns):
    path = CLEAN_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required cleaned dataset not found: {path}")
    frame = pd.read_csv(path)
    missing_columns = set(required_columns) - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{filename} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    return frame


def numeric_columns(frame, columns):
    """Safely convert the requested fields; malformed values become missing."""
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def performance_summary(marks):
    """Summarize each subject-period-assessment group using valid scores only."""
    marks = numeric_columns(marks, ["marks_obtained", "max_marks"])
    marks["period"] = marks["period"].fillna("Unknown").astype(str)
    marks["assessment_type"] = marks["assessment_type"].fillna("Unknown").astype(str)

    marks["score_percentage"] = (
        marks["marks_obtained"] / marks["max_marks"] * 100
    )
    valid = (
        marks["marks_obtained"].notna()
        & marks["max_marks"].notna()
        & np.isfinite(marks["marks_obtained"])
        & np.isfinite(marks["max_marks"])
        & (marks["max_marks"] > 0)
        & (marks["marks_obtained"] >= 0)
        & (marks["marks_obtained"] <= marks["max_marks"])
    )
    marks["valid_score"] = valid
    marks["passed"] = valid & (marks["score_percentage"] >= PASS_THRESHOLD_PERCENT)
    group_columns = ["subject_id", "period", "assessment_type"]

    rows = []
    for keys, group in marks.groupby(group_columns, dropna=False, sort=True):
        valid_group = group.loc[group["valid_score"], "score_percentage"].dropna()
        valid_count = int(group["valid_score"].sum())
        pass_count = int(group["passed"].sum())
        row = dict(zip(group_columns, keys))
        row.update({
            "assessment_records": len(group),
            "valid_scores": valid_count,
            "missing_or_invalid_scores": len(group) - valid_count,
            "pass_count": pass_count,
            "pass_rate_percent": (
                round(pass_count / valid_count * 100, 2) if valid_count else pd.NA
            ),
            "mean_score_percent": round(valid_group.mean(), 2) if valid_count else pd.NA,
            "median_score_percent": round(valid_group.median(), 2) if valid_count else pd.NA,
            "std_score_percent": round(valid_group.std(), 2) if valid_count > 1 else pd.NA,
            "min_score_percent": round(valid_group.min(), 2) if valid_count else pd.NA,
            "q1_score_percent": round(valid_group.quantile(0.25), 2) if valid_count else pd.NA,
            "q3_score_percent": round(valid_group.quantile(0.75), 2) if valid_count else pd.NA,
            "max_score_percent": round(valid_group.max(), 2) if valid_count else pd.NA,
        })
        rows.append(row)

    columns = group_columns + [
        "assessment_records", "valid_scores", "missing_or_invalid_scores",
        "pass_count", "pass_rate_percent", "mean_score_percent",
        "median_score_percent", "std_score_percent", "min_score_percent",
        "q1_score_percent", "q3_score_percent", "max_score_percent",
    ]
    summary = pd.DataFrame(rows, columns=columns)
    return marks, summary


def attendance_summary(attendance, subject_ids):
    attendance = numeric_columns(attendance, ["attended_classes", "total_classes"])
    attendance["attendance_percent"] = (
        attendance["attended_classes"] / attendance["total_classes"] * 100
    )
    valid = (
        attendance["attended_classes"].notna()
        & attendance["total_classes"].notna()
        & np.isfinite(attendance["attended_classes"])
        & np.isfinite(attendance["total_classes"])
        & (attendance["attended_classes"] >= 0)
        & (attendance["total_classes"] > 0)
        & (attendance["attended_classes"] <= attendance["total_classes"])
    )
    attendance["valid_attendance"] = valid
    rows = []
    for subject_id in subject_ids:
        group = attendance.loc[attendance["subject_id"] == subject_id]
        usable = group.loc[group["valid_attendance"], "attendance_percent"]
        rows.append({
            "subject_id": subject_id,
            "attendance_records": len(group),
            "valid_attendance_records": int(group["valid_attendance"].sum()),
            "missing_or_invalid_attendance_records": len(group) - int(group["valid_attendance"].sum()),
            "mean_student_attendance_percent": round(usable.mean(), 2) if not usable.empty else pd.NA,
        })
    return pd.DataFrame(rows)


def engagement_summary(engagement, subject_ids):
    engagement = numeric_columns(engagement, [
        "assignments_submitted", "total_assignments",
        "quizzes_attempted", "total_quizzes",
    ])
    assignment_valid = (
        engagement["assignments_submitted"].notna()
        & engagement["total_assignments"].notna()
        & np.isfinite(engagement["assignments_submitted"])
        & np.isfinite(engagement["total_assignments"])
        & (engagement["total_assignments"] > 0)
        & (engagement["assignments_submitted"] >= 0)
        & (engagement["assignments_submitted"] <= engagement["total_assignments"])
    )
    quiz_valid = (
        engagement["quizzes_attempted"].notna()
        & engagement["total_quizzes"].notna()
        & np.isfinite(engagement["quizzes_attempted"])
        & np.isfinite(engagement["total_quizzes"])
        & (engagement["total_quizzes"] > 0)
        & (engagement["quizzes_attempted"] >= 0)
        & (engagement["quizzes_attempted"] <= engagement["total_quizzes"])
    )

    rows = []
    for subject_id in subject_ids:
        group = engagement.loc[engagement["subject_id"] == subject_id]
        assignments = group.loc[assignment_valid.loc[group.index]]
        quizzes = group.loc[quiz_valid.loc[group.index]]
        submitted = assignments["assignments_submitted"].sum()
        assignment_opportunities = assignments["total_assignments"].sum()
        attempted = quizzes["quizzes_attempted"].sum()
        quiz_opportunities = quizzes["total_quizzes"].sum()
        rows.append({
            "subject_id": subject_id,
            "engagement_records": len(group),
            "valid_assignment_records": len(assignments),
            "missing_or_invalid_assignment_records": len(group) - len(assignments),
            "assignment_submission_rate_percent": (
                round(submitted / assignment_opportunities * 100, 2)
                if assignment_opportunities else pd.NA
            ),
            "valid_quiz_records": len(quizzes),
            "missing_or_invalid_quiz_records": len(group) - len(quizzes),
            "quiz_participation_rate_percent": (
                round(attempted / quiz_opportunities * 100, 2)
                if quiz_opportunities else pd.NA
            ),
        })
    return pd.DataFrame(rows)


def main():
    marks = load_cleaned_csv(
        "clean_marks.csv",
        ["student_id", "subject_id", "period", "assessment_type", "marks_obtained", "max_marks"],
    )
    attendance = load_cleaned_csv(
        "clean_attendance.csv", ["subject_id", "attended_classes", "total_classes"]
    )
    engagement = load_cleaned_csv(
        "clean_engagement.csv",
        ["subject_id", "assignments_submitted", "total_assignments", "quizzes_attempted", "total_quizzes"],
    )
    subjects = load_cleaned_csv("clean_subjects.csv", ["subject_id", "subject_name"])
    subject_ids = subjects["subject_id"].dropna().astype(str).sort_values().unique()

    marks_with_percentages, performance = performance_summary(marks)
    attendance = attendance_summary(attendance, subject_ids)
    engagement = engagement_summary(engagement, subject_ids)
    support = attendance.merge(engagement, on="subject_id", how="outer")
    support = support.merge(subjects[["subject_id", "subject_name"]], on="subject_id", how="left")
    support = support[["subject_id", "subject_name"] + [
        column for column in support.columns if column not in {"subject_id", "subject_name"}
    ]]
    performance = performance.merge(subjects[["subject_id", "subject_name"]], on="subject_id", how="left")
    performance = performance[["subject_id", "subject_name"] + [
        column for column in performance.columns if column not in {"subject_id", "subject_name"}
    ]]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    performance_path = REPORT_DIR / "subject_performance_summary.csv"
    support_path = REPORT_DIR / "subject_support_summary.csv"
    performance.to_csv(performance_path, index=False)
    support.to_csv(support_path, index=False)

    valid_scores = marks_with_percentages.loc[marks_with_percentages["valid_score"], "score_percentage"]
    print("Cleaned assessment, attendance, engagement, and subject datasets loaded.")
    print("\n========== NORMALIZED SCORE PERCENTAGES ==========")
    print(marks_with_percentages[[
        "student_id", "subject_id", "period", "assessment_type",
        "marks_obtained", "max_marks", "score_percentage",
    ]].head(10).to_string(index=False))
    print("\nAverage valid score percentage:", round(valid_scores.mean(), 2))
    print(f"\nSaved performance summaries: {performance_path}")
    print(f"Saved attendance and engagement summaries: {support_path}")
    print(f"Pass threshold: {PASS_THRESHOLD_PERCENT:.0f}% (pass rate uses valid scores only).")


if __name__ == "__main__":
    main()
