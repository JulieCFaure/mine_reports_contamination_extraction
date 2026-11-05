from pathlib import Path
from Helper_functions.table_extraction import extract_tables_from_manifest


PROJECT_ROOT = Path(".").resolve()

extract_tables_from_manifest(
    in_csv=Path("tables_to_extract/WR_tables_to_extract.csv"),
    out_dir=Path("outputs/extracted_curated_tables/WR_tables"),
    project_root=PROJECT_ROOT,
)

