
DROP_COLS = [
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


def load_pipeline_artifacts(model_dir: Path):
    pipeline_path = model_dir / "attrition_pipeline.joblib"
    cols_path = model_dir / "feature_columns.json"

    if not pipeline_path.exists() or not cols_path.exists():
        raise FileNotFoundError(
            "Berkas model belum lengkap. Pastikan model/attrition_pipeline.joblib "
            "dan model/feature_columns.json tersedia."
        )

    pipeline = joblib.load(pipeline_path)
    with open(cols_path, "r", encoding="utf-8") as f:
        feature_cols = json.load(f)
    return pipeline, feature_cols


def select_feature_columns(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    data = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore").copy()
    return data.reindex(columns=feature_cols)


def run_prediction(
    input_csv: Path,
    model_dir: Path,
    output_csv: Path | None = None,
    threshold: float = 0.50,
) -> pd.DataFrame:
    raw_df = pd.read_csv(input_csv)
    pipeline, feature_cols = load_pipeline_artifacts(model_dir)

    X_input = select_feature_columns(raw_df, feature_cols)
    probabilities = pipeline.predict_proba(X_input)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    result = raw_df.copy()
    result["attrition_probability"] = probabilities.round(4)
    result["attrition_prediction"] = predictions
    result["attrition_label"] = pd.Series(predictions).map({0: "No (Stay)", 1: "Yes (Leave)"})

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_csv, index=False)

    return result


def main():
    parser = argparse.ArgumentParser(description="Prediksi risiko HR Attrition Jaya Jaya Maju.")
    parser.add_argument("--input", required=True, type=Path, help="Path file CSV data karyawan.")
    parser.add_argument("--model-dir", default=Path("model"), type=Path, help="Folder pipeline model.")
    parser.add_argument("--output", type=Path, default=None, help="Path simpan hasil CSV (opsional).")
    parser.add_argument("--threshold", type=float, default=0.50, help="Ambang probabilitas kelas 1.")
    args = parser.parse_args()

    result = run_prediction(args.input, args.model_dir, args.output, threshold=args.threshold)
    preview_cols = [
        c for c in ["EmployeeId", "attrition_probability", "attrition_prediction", "attrition_label"]
        if c in result.columns
    ]
    print(result[preview_cols].head(10).to_string(index=False))
    if args.output:
        print(f"\nHasil prediksi tersimpan di: {args.output}")


if __name__ == "__main__":
    main()
