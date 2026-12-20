import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def load_artifacts(model_dir: Path):
    model_path = model_dir / "rf_attrition_model.joblib"
    cols_path = model_dir / "feature_columns.json"

    if not model_path.exists() or not cols_path.exists():
        raise FileNotFoundError(
            "Artefak model belum lengkap. Pastikan rf_attrition_model.joblib "
            "dan feature_columns.json ada di folder model/."
        )

    model = joblib.load(model_path)
    with open(cols_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    return model, feature_cols


def preprocess_input(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    data = df.copy()

    cols_to_drop = [
        "EmployeeId",
        "Attrition",
        "AttritionStatus",
        "EducationLabel",
        "JobSatisfactionLabel",
        "EnvironmentSatisfactionLabel",
        "WorkLifeBalanceLabel",
        "EmployeeCount",
        "Over18",
        "StandardHours",
    ]
    data = data.drop(columns=[c for c in cols_to_drop if c in data.columns], errors="ignore")

    encoded = pd.get_dummies(data, drop_first=True)
    aligned = encoded.reindex(columns=feature_cols, fill_value=0)
    return aligned


def predict_attrition(input_csv: Path, model_dir: Path, output_csv: Path | None = None) -> pd.DataFrame:
    raw_df = pd.read_csv(input_csv)
    model, feature_cols = load_artifacts(model_dir)
    X_ready = preprocess_input(raw_df, feature_cols)

    preds = model.predict(X_ready)
    probs = model.predict_proba(X_ready)[:, 1]

    result = raw_df.copy()
    result["Attrition_Prediction"] = preds
    result["Attrition_Risk_Label"] = pd.Series(preds).map({0: "No (Stay)", 1: "Yes (Leave)"})
    result["Attrition_Probability"] = probs.round(4)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_csv, index=False)

    return result


def main():
    parser = argparse.ArgumentParser(description="Prediksi risiko HR Attrition Jaya Jaya Maju.")
    parser.add_argument("--input", required=True, type=Path, help="Path file CSV data karyawan.")
    parser.add_argument("--model-dir", default=Path("model"), type=Path, help="Folder artefak model.")
    parser.add_argument("--output", type=Path, default=None, help="Path simpan hasil CSV (opsional).")
    args = parser.parse_args()

    result = predict_attrition(args.input, args.model_dir, args.output)

    preview_cols = [
        c
        for c in ["EmployeeId", "Attrition_Prediction", "Attrition_Risk_Label", "Attrition_Probability"]
        if c in result.columns
    ]
    print(result[preview_cols].head(10).to_string(index=False))
    if args.output:
        print(f"\nHasil prediksi disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
