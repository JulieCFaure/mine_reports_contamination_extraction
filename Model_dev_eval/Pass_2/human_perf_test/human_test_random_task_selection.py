import json

ids = [2030, 2137, 2151, 2178, 2078, 2119, 2088, 2032, 2169, 1954,
       2146, 2089, 2105, 2086, 2108, 1978, 1955, 1970, 1964, 2109]

with open("Model_dev_eval/Pass_2/human_perf_test/project-17-at-2026-08-12-10-25-4600c998.json", "r", encoding="utf-8") as f:
    tasks = json.load(f)

clean = [
    {"data": task["data"]}
    for task in tasks
    if task["id"] in ids
]

with open("Model_dev_eval/Pass_2/human_perf_test/clean_master.json", "w", encoding="utf-8") as f:
    json.dump(clean, f, indent=2, ensure_ascii=False)

print(len(clean), "tasks saved")