import pandas as pd

path = (
    "Model_dev_eval/Pass_2/Performance_results/"
    "pass2_test_comparison.csv"
)

df = pd.read_csv(path)

fields = [
    "measurement_type",
    "sample_medium",
    "environment_or_facility_location",
    "source_context",
    "seasonality",
    "year_of_concern",
]

for field in fields:
    errors = df[
        df[f"{field}_match"] == False
    ]

    print(f"\n=== {field}: {len(errors)} errors ===")

    print(
        errors.groupby(
            [f"{field}_gold", f"{field}_pred"]
        )
        .size()
        .sort_values(ascending=False)
        .head(15)
    )