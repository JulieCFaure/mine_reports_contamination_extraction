from pathlib import Path
import pandas as pd
import re

ROOT = Path("/home/EAWAG/faurejul/GWF_NLP_Code")
FAISS_ROOT = ROOT / "faiss_indexes_NEW"
PASS1_ROOT = ROOT / "outputs" / "pass1_batch"

MISSING_IDS = """
5fa1e41d4635c865df00d117
5fa1e41f4635c865df00d1b7
5fa1e4214635c865df00d1f9
5fa1e4234635c865df00d286
5fa1e4234635c865df00d2e4
5fa1e4244635c865df00d305
5fa1e4254635c865df00d318
5fa1e4264635c865df00d34f
5fa1e4274635c865df00d3a7
5fa1e4284635c865df00d401
5fa1e4284635c865df00d490
5fa1e4294635c865df00d529
5fa1e42a4635c865df00d57f
5fa1e42c4635c865df00d5bf
5fa1e42d4635c865df00d5f1
5fa1e42e4635c865df00d616
5fa1e42f4635c865df00d64c
5fa1e4304635c865df00d68e
5fa1e4334635c865df00d71a
5fa1e43a4635c865df00d795
5fa1e43b4635c865df00d7bb
5fa1e43c4635c865df00d802
5fa1e43d4635c865df00d827
5fa1e43f4635c865df00d8a5
5fa1e4414635c865df00d91f
5fa1e4424635c865df00d938
5fa1e4434635c865df00d945
5fa1e4444635c865df00d956
6581f71e18456f001bc7a3c4
65b3e2957c6b1c00222b1eef
""".split()

# ---------------------------------------------------------
# Find the mine-list CSV
# ---------------------------------------------------------

csv_candidates = [
    ROOT / "Data" / "S_and_P_join_practicum.csv",
    ROOT / "Data" / "S_and_P_data" / "S_and_P_join_practicum.csv",
    ROOT / "Data" / "S_P_data" / "S_and_P_join_practicum.csv",
]

csv_path = next((p for p in csv_candidates if p.exists()), None)

if csv_path is None:
    raise FileNotFoundError("Could not find S_and_P_join_practicum.csv")

df = pd.read_csv(csv_path, dtype=str).fillna("")

def find_column(candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None

id_col = find_column(["ID", "mine_id", "Mine ID"])
name_col = find_column(["JF_Name", "mine_name", "Mine name", "Name"])
flag_col = find_column([
    "Extracted_for_practicum",
    "extracted_for_practicum"
])

if id_col is None:
    raise ValueError(f"Mine ID column not found. Columns: {list(df.columns)}")

# ---------------------------------------------------------
# Find possible logs
# ---------------------------------------------------------

log_files = []

for pattern in ["*.log", "*.out", "*.err"]:
    log_files.extend(ROOT.rglob(pattern))

log_files = sorted(set(log_files))

# ---------------------------------------------------------
# Check each missing mine
# ---------------------------------------------------------

rows = []

for mine_id in MISSING_IDS:
    match = df[df[id_col].str.strip() == mine_id]

    if match.empty:
        mine_name = ""
        practicum_flag = "NOT IN CSV"
    else:
        row = match.iloc[0]
        mine_name = row[name_col].strip() if name_col else ""
        practicum_flag = row[flag_col].strip() if flag_col else "NO FLAG COLUMN"

    retriever_dirs = [
        p for p in FAISS_ROOT.iterdir()
        if p.is_dir() and mine_id.lower() in p.name.lower()
    ]

    retriever_dir = retriever_dirs[0] if retriever_dirs else None

    n_chunks = None
    retriever_error = ""

    if retriever_dir:
        index_file = retriever_dir / "index.faiss"

        try:
            import faiss
            index = faiss.read_index(str(index_file))
            n_chunks = int(index.ntotal)
        except Exception as exc:
            retriever_error = f"{type(exc).__name__}: {exc}"

    expected_pass1_dir = PASS1_ROOT / mine_id

    # Search for Pass 1 outputs anywhere under outputs
    partial_files = [
        str(p.relative_to(ROOT))
        for p in (ROOT / "outputs").rglob("*")
        if p.is_file()
        and mine_id.lower() in str(p).lower()
        and "pass1" in str(p).lower()
    ]

    # Search logs for either mine ID or mine name
    log_hits = []

    search_terms = [mine_id]
    if mine_name:
        search_terms.append(mine_name)

    for log_file in log_files:
        try:
            text = log_file.read_text(
                encoding="utf-8",
                errors="replace"
            )

            matching_lines = []

            for line_number, line in enumerate(text.splitlines(), start=1):
                if any(
                    term.lower() in line.lower()
                    for term in search_terms
                    if term
                ):
                    matching_lines.append(
                        f"{log_file.name}:{line_number}: {line[:300]}"
                    )

            log_hits.extend(matching_lines[-5:])

        except Exception:
            pass

    rows.append({
        "mine_id": mine_id,
        "mine_name": mine_name,
        "practicum_flag": practicum_flag,
        "retriever_folder": retriever_dir.name if retriever_dir else "",
        "retriever_chunks": n_chunks,
        "retriever_error": retriever_error,
        "pass1_folder_exists": expected_pass1_dir.exists(),
        "partial_pass1_files": " | ".join(partial_files[:5]),
        "log_hits": " | ".join(log_hits[-10:]),
    })

result = pd.DataFrame(rows)

print("\nSUMMARY")
print("=" * 100)

print(
    result[
        [
            "mine_id",
            "mine_name",
            "practicum_flag",
            "retriever_chunks",
            "pass1_folder_exists",
        ]
    ].to_string(index=False)
)

print("\n\nMINES NEVER MENTIONED IN ANY LOG")
print("=" * 100)

never_logged = result[result["log_hits"].eq("")]

print(
    never_logged[
        ["mine_id", "mine_name", "retriever_chunks"]
    ].to_string(index=False)
    if not never_logged.empty
    else "None"
)

print("\n\nMINES MENTIONED IN LOGS")
print("=" * 100)

logged = result[result["log_hits"].ne("")]

for _, row in logged.iterrows():
    print(f"\n{row['mine_id']} — {row['mine_name']}")
    print(row["log_hits"])

print("\n\nPARTIAL PASS 1 FILES FOUND ELSEWHERE")
print("=" * 100)

partial = result[result["partial_pass1_files"].ne("")]

for _, row in partial.iterrows():
    print(f"\n{row['mine_id']} — {row['mine_name']}")
    print(row["partial_pass1_files"])

if partial.empty:
    print("None")

output = (
    ROOT
    / "outputs"
    / "practicum_analyses"
    / "missing_pass1_investigation.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(output, index=False)

print("\n\nSaved detailed results to:")
print(output)