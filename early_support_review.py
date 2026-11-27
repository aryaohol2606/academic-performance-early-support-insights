"""Create a privacy-conscious list of student-subject records for faculty review.

The output is an indicator-based review aid. It does not classify students or
determine academic outcomes.
"""

from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "cleaned_data"
REPORT_DIR = BASE_DIR / "reports"
OUTPUT_PATH = REPORT_DIR / "early_support_review.csv"
NOTES_PATH = REPORT_DIR / "early_support_indicator_notes.md"

ATTENDANCE_THRESHOLD = 75.0
ASSESSMENT_THRESHOLD = 40.0
ASSIGNMENT_THRESHOLD = 50.0
QUIZ_THRESHOLD = 50.0


def load_csv(directory, filename, required_columns):
    path = directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required input not found: {path}")
    frame = pd.read_csv(path)
    missing = set(required_columns) - set(frame.columns)
    if missing:
        raise ValueError(
            f"{filename} is missing required columns: "
            f"{', '.join(sorted(missing))}"
        )
    return frame


def numeric(frame, columns):
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def require_unique_keys(frame, keys, label):
    duplicates = frame.duplicated(keys, keep=False)
    if duplicates.any():
        samples = frame.loc[duplicates, keys].head(5).to_dict("records")
        raise ValueError(
            f"{label} contains repeated keys {keys}; resolve or review them "
            f"before generating the review list. Examples: {samples}"
        )


def valid_percentage(numerator, denominator, upper_bound=True):
    """Return (percentage, validity); invalid/missing values are never zero."""
    if pd.isna(numerator) or pd.isna(denominator):
        return None, False
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        return None, False
    if numerator < 0 or (upper_bound and numerator > denominator):
        return None, False
    return numerator / denominator * 100, True


def build_review_list(marks, attendance, engagement, subjects, performance, support):
    """Build one row per flagged student and subject, preserving assessment context."""
    marks = numeric(marks, ["marks_obtained", "max_marks"])
    attendance = numeric(attendance, ["attended_classes", "total_classes"])
    engagement = numeric(engagement, [
        "assignments_submitted", "total_assignments",
        "quizzes_attempted", "total_quizzes",
    ])
    performance = numeric(performance, ["mean_score_percent", "pass_rate_percent"])
    support = numeric(support, [
        "mean_student_attendance_percent",
        "assignment_submission_rate_percent",
        "quiz_participation_rate_percent",
    ])

    attendance_key = ["student_id", "subject_id"]
    mark_key = ["student_id", "subject_id", "period", "assessment_type"]
    require_unique_keys(attendance, attendance_key, "clean_attendance.csv")
    require_unique_keys(engagement, attendance_key, "clean_engagement.csv")
    require_unique_keys(marks, mark_key, "clean_marks.csv")
    require_unique_keys(
        performance, ["subject_id", "period", "assessment_type"],
        "subject_performance_summary.csv",
    )
    require_unique_keys(subjects, ["subject_id"], "clean_subjects.csv")
    require_unique_keys(support, ["subject_id"], "subject_support_summary.csv")

    # Indexes allow direct student-subject lookups without bringing student
    # names into the output.
    attendance_by_key = attendance.set_index(attendance_key, drop=False)
    engagement_by_key = engagement.set_index(attendance_key, drop=False)
    marks_by_key = {
        key: group
        for key, group in marks.groupby(attendance_key, sort=False, dropna=False)
    }
    performance_by_key = performance.set_index(
        ["subject_id", "period", "assessment_type"]
    )
    subjects_by_id = subjects.set_index("subject_id")
    support_by_id = support.set_index("subject_id")

    key_rows = pd.concat([
        marks[attendance_key], attendance[attendance_key], engagement[attendance_key],
    ]).drop_duplicates()
    key_rows = key_rows.dropna(subset=attendance_key).sort_values(attendance_key)
    review_rows = []

    for student_id, subject_id in key_rows.itertuples(index=False, name=None):
        lookup_key = (student_id, subject_id)
        flags = []
        row = {
            "student_id": student_id,
            "subject_id": subject_id,
            "subject_name": (
                subjects_by_id.at[subject_id, "subject_name"]
                if subject_id in subjects_by_id.index else pd.NA
            ),
        }

        # Attendance indicator, calculated for this student and subject.
        attendance_percent = None
        attendance_status = "no_record"
        if lookup_key in attendance_by_key.index:
            record = attendance_by_key.loc[lookup_key]
            attendance_percent, valid = valid_percentage(
                record["attended_classes"], record["total_classes"]
            )
            attendance_status = "available" if valid else "missing_or_invalid"
            if valid and attendance_percent < ATTENDANCE_THRESHOLD:
                flags.append("attendance_below_75_percent")
        row["attendance_percent"] = (
            round(attendance_percent, 2) if attendance_percent is not None else pd.NA
        )
        row["attendance_data_status"] = attendance_status

        # Individual assignment and quiz rates; denominators are checked before
        # thresholds are applied.
        assignment_percent = None
        assignment_status = "no_record"
        quiz_percent = None
        quiz_status = "no_record"
        if lookup_key in engagement_by_key.index:
            record = engagement_by_key.loc[lookup_key]
            assignment_percent, assignment_valid = valid_percentage(
                record["assignments_submitted"], record["total_assignments"]
            )
            quiz_percent, quiz_valid = valid_percentage(
                record["quizzes_attempted"], record["total_quizzes"]
            )
            assignment_status = "available" if assignment_valid else "missing_or_invalid"
            quiz_status = "available" if quiz_valid else "missing_or_invalid"
            if assignment_valid and assignment_percent < ASSIGNMENT_THRESHOLD:
                flags.append("assignment_submission_below_50_percent")
            if quiz_valid and quiz_percent < QUIZ_THRESHOLD:
                flags.append("quiz_participation_below_50_percent")
        row["assignment_submission_percent"] = (
            round(assignment_percent, 2) if assignment_percent is not None else pd.NA
        )
        row["assignment_data_status"] = assignment_status
        row["quiz_participation_percent"] = (
            round(quiz_percent, 2) if quiz_percent is not None else pd.NA
        )
        row["quiz_data_status"] = quiz_status

        # Each valid below-threshold mark remains explicitly identified by
        # period and assessment type. Missing/invalid marks add no flag.
        below_threshold_contexts = []
        assessment_rows = marks_by_key.get(lookup_key)
        valid_assessments = 0
        if assessment_rows is not None:
            for assessment in assessment_rows.itertuples(index=False):
                score = assessment.marks_obtained
                maximum = assessment.max_marks
                score_percent, valid = valid_percentage(score, maximum)
                valid = valid and score <= maximum
                if not valid:
                    continue
                valid_assessments += 1
                if score_percent >= ASSESSMENT_THRESHOLD:
                    continue

                flags.append("assessment_performance_below_40_percent")
                period = "Unknown" if pd.isna(assessment.period) else str(assessment.period)
                assessment_type = (
                    "Unknown" if pd.isna(assessment.assessment_type)
                    else str(assessment.assessment_type)
                )
                context_key = (subject_id, period, assessment_type)
                context = performance_by_key.loc[context_key] if context_key in performance_by_key.index else None
                subject_mean = context["mean_score_percent"] if context is not None else pd.NA
                subject_pass_rate = context["pass_rate_percent"] if context is not None else pd.NA
                mean_text = "unavailable" if pd.isna(subject_mean) else f"{subject_mean:.2f}%"
                pass_text = "unavailable" if pd.isna(subject_pass_rate) else f"{subject_pass_rate:.2f}%"
                below_threshold_contexts.append(
                    f"{period} / {assessment_type}: {score_percent:.2f}% "
                    f"(subject mean {mean_text}; subject pass rate {pass_text})"
                )

        row["valid_assessment_records"] = valid_assessments
        row["missing_or_invalid_assessment_records"] = (
            len(assessment_rows) - valid_assessments if assessment_rows is not None else 0
        )
        row["assessment_results_below_40_percent"] = "; ".join(below_threshold_contexts)

        # Include subject aggregates for context, without adding student names.
        subject_context = (
            support_by_id.loc[subject_id] if subject_id in support_by_id.index else None
        )
        for target, source in (
            ("subject_mean_attendance_percent", "mean_student_attendance_percent"),
            ("subject_assignment_submission_rate_percent", "assignment_submission_rate_percent"),
            ("subject_quiz_participation_rate_percent", "quiz_participation_rate_percent"),
        ):
            row[target] = subject_context[source] if subject_context is not None else pd.NA

        row["review_indicators"] = "; ".join(dict.fromkeys(flags))
        if flags:
            review_rows.append(row)

    output_columns = [
        "student_id", "subject_id", "subject_name", "review_indicators",
        "attendance_percent", "attendance_data_status",
        "assignment_submission_percent", "assignment_data_status",
        "quiz_participation_percent", "quiz_data_status",
        "valid_assessment_records", "missing_or_invalid_assessment_records",
        "assessment_results_below_40_percent",
        "subject_mean_attendance_percent",
        "subject_assignment_submission_rate_percent",
        "subject_quiz_participation_rate_percent",
    ]
    return pd.DataFrame(review_rows, columns=output_columns)


def write_indicator_notes():
    notes = """# Early-support review indicators

This list is an aid for faculty review. A flag identifies a recorded indicator
below its stated threshold; it does not classify a student as weak or at risk,
and it must not determine an academic outcome.

## Definitions

- **Attendance:** a student's attended classes divided by total classes for
  that subject, multiplied by 100. A flag is raised below 75%.
- **Assessment performance:** marks obtained divided by maximum marks,
  multiplied by 100. A flag is raised below 40%. Each result retains its
  assessment period and type, such as Midterm / Quiz.
- **Assignment submission:** assignments submitted divided by total
  assignments, multiplied by 100. A flag is raised below 50%.
- **Quiz participation:** quizzes attempted divided by total quizzes,
  multiplied by 100. A flag is raised below 50%.

Missing, nonnumeric, non-finite, out-of-range scores, and invalid or zero
denominators are marked unavailable and do not trigger flags. Missing marks are
not treated as zero or as failures. Assessment details include the matching
subject-period-type mean score and pass rate when available. Subject attendance
and engagement context comes from the generated subject summary.

## Limitations

These thresholds are simple review signals, not validated predictors of
learning outcomes. The indicators do not account for accommodations, timing,
assessment difficulty, or reasons for absence and nonparticipation. Attendance
and engagement are snapshots from the supplied records; faculty should check
data completeness and discuss context with students before deciding on support.
"""
    NOTES_PATH.write_text(notes, encoding="utf-8")


def main():
    marks = load_csv(CLEAN_DIR, "clean_marks.csv", [
        "student_id", "subject_id", "period", "assessment_type",
        "marks_obtained", "max_marks",
    ])
    attendance = load_csv(CLEAN_DIR, "clean_attendance.csv", [
        "student_id", "subject_id", "attended_classes", "total_classes",
    ])
    engagement = load_csv(CLEAN_DIR, "clean_engagement.csv", [
        "student_id", "subject_id", "assignments_submitted", "total_assignments",
        "quizzes_attempted", "total_quizzes",
    ])
    subjects = load_csv(CLEAN_DIR, "clean_subjects.csv", ["subject_id", "subject_name"])
    performance = load_csv(REPORT_DIR, "subject_performance_summary.csv", [
        "subject_id", "period", "assessment_type", "mean_score_percent", "pass_rate_percent",
    ])
    support = load_csv(REPORT_DIR, "subject_support_summary.csv", [
        "subject_id", "mean_student_attendance_percent",
        "assignment_submission_rate_percent", "quiz_participation_rate_percent",
    ])

    review = build_review_list(marks, attendance, engagement, subjects, performance, support)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    review.to_csv(OUTPUT_PATH, index=False)
    write_indicator_notes()
    print(f"Saved {len(review)} student-subject review rows to: {OUTPUT_PATH}")
    print(f"Saved indicator definitions and limitations to: {NOTES_PATH}")
    print("Review flags are prompts for faculty review, not student classifications.")


if __name__ == "__main__":
    main()
