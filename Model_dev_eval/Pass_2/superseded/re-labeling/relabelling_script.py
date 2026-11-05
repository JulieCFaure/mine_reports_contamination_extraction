import copy
import json
import uuid
from pathlib import Path


INPUT_PATH = Path(
    "Model_dev_eval/re-labeling/"
    "pass2_all_chunks_to_relabel_2026_06_19.json"
)

OUTPUT_PATH = Path(
    "Model_dev_eval/re-labeling/"
    "pass2_all_chunks_new_schema_2026_06_29.json"
)


# Only mappings that are safe without rereading the chunk.
MEASUREMENT_MAP = {
    "dissolved": ("dissolved", "water"),
    "total": ("total", "water"),
    "total and dissolved": ("total and dissolved", "water"),
}

LOCATION_MAP = {
    "tailings": "tailings pond",
    "waste rock / waste dumps": "waste rock / waste dumps",
    "creek or river": "creek or river or lake",
    "creek or river or lake": "creek or river or lake",
    "seepage": "seepage",
    "pond inlet": "pond inlet",
    "monitoring well": "groundwater / monitoring well",
    "permitted discharge site": "permitted discharge site",
    "pit lake": "pit lake",
    "plant site / pit site": "broad plant site / pit site",
    "unknown": "unknown / needs RAG",
    "not applicable": "not applicable",
}

# These old labels do not safely identify a new environment/facility
# location. Leave the new field empty and request manual review.
AMBIGUOUS_LOCATIONS = {
    "vegetation",
    "animal samples",
    "in dust / soil",
}

SOURCE_CONTEXT_MAP = {
    "unknown": "unknown / needs RAG",
}

YEAR_MAP = {
    "several years (specify below)": "several years",
    "Unknown": "unknown",
}

MONTH_MAP = {
    "Unknown": "unknown",
}

SEASON_MAP = {
    "concern associated with spring": "spring",
    "concern associated with summer": "summer",
    "concern associated with fall": "fall",
    "concern associated with winter": "winter",
}


def get_item(result, name):
    """Return the first Label Studio result item with this from_name."""
    return next(
        (item for item in result if item.get("from_name") == name),
        None,
    )


def get_choices(result, name):
    item = get_item(result, name)
    return item.get("value", {}).get("choices", []) if item else []


def get_choice(result, name):
    choices = get_choices(result, name)
    return choices[0] if choices else None


def get_text(result, name):
    item = get_item(result, name)
    return item.get("value", {}).get("text", []) if item else []


def choice_item(name, choices, template=None):
    """Create a Choices result, optionally preserving the old item ID."""
    if not choices:
        return None

    item = copy.deepcopy(template) if template else {}
    item.update(
        {
            "id": item.get("id", uuid.uuid4().hex[:10]),
            "from_name": name,
            "to_name": "text",
            "type": "choices",
            "origin": item.get("origin", "manual"),
            "value": {"choices": choices},
        }
    )
    return item


def text_item(name, values, template=None):
    """Create a TextArea result, optionally preserving the old item ID."""
    values = [
        value.strip()
        for value in values
        if isinstance(value, str) and value.strip()
    ]
    if not values:
        return None

    item = copy.deepcopy(template) if template else {}
    item.update(
        {
            "id": item.get("id", uuid.uuid4().hex[:10]),
            "from_name": name,
            "to_name": "text",
            "type": "textarea",
            "origin": item.get("origin", "manual"),
            "value": {"text": values},
        }
    )
    return item


def add(output, item):
    """Append a generated result item only when it has a value."""
    if item is not None:
        output.append(item)


def migrate_result(old_result):
    """Convert one annotation or draft result to the new interface."""
    new_result = []
    needs_manual_review = False

    old_measurement = get_choice(old_result, "measurement_name")
    old_location = get_choice(old_result, "location_of_concern")

    # Measurement: only the three water mappings are automatic.
    if old_measurement in MEASUREMENT_MAP:
        measurement_type, sample_medium = MEASUREMENT_MAP[old_measurement]
        add(
            new_result,
            choice_item("measurement_type", [measurement_type]),
        )
        add(
            new_result,
            choice_item("sample_medium", [sample_medium]),
        )
    else:
        # Includes unknown, missing, sediment, and tissue/leaves.
        needs_manual_review = True

    # Environment/facility location.
    if old_location in LOCATION_MAP:
        add(
            new_result,
            choice_item(
                "environment_or_facility_location",
                [LOCATION_MAP[old_location]],
                get_item(old_result, "location_of_concern"),
            ),
        )
    else:
        # Includes vegetation, animal samples, soil/dust, missing,
        # and any unexpected old value.
        needs_manual_review = True

    # Source context keeps its name; only "unknown" changes wording.
    source_context = get_choice(old_result, "source_context")
    if source_context:
        add(
            new_result,
            choice_item(
                "source_context",
                [SOURCE_CONTEXT_MAP.get(source_context, source_context)],
                get_item(old_result, "source_context"),
            ),
        )

    # Exact concern location.
    add(
        new_result,
        text_item(
            "concern_location_name",
            get_text(old_result, "site_name"),
            get_item(old_result, "site_name"),
        ),
    )

    # Seasonality.
    old_seasons = get_choices(old_result, "seasonality")
    if old_seasons:
        if old_seasons == ["existing but unknown seasonality"]:
            add(
                new_result,
                choice_item(
                    "seasonality",
                    ["unknown"],
                    get_item(old_result, "seasonality"),
                ),
            )
        else:
            has_freshet = "concern linked to freshet" in old_seasons
            named_seasons = [
                SEASON_MAP[value]
                for value in old_seasons
                if value in SEASON_MAP
            ]

            if has_freshet:
                add(
                    new_result,
                    choice_item(
                        "seasonality",
                        ["linked to freshet"],
                        get_item(old_result, "seasonality"),
                    ),
                )
                if named_seasons:
                    add(
                        new_result,
                        text_item(
                            "other_seasonality",
                            ["Also associated with: "
                             + ", ".join(named_seasons)],
                        ),
                    )
            elif named_seasons:
                add(
                    new_result,
                    choice_item(
                        "seasonality",
                        ["other seasonality"],
                        get_item(old_result, "seasonality"),
                    ),
                )
                add(
                    new_result,
                    text_item(
                        "other_seasonality",
                        [", ".join(named_seasons)],
                    ),
                )
            else:
                needs_manual_review = True

    # Concentration text fields already use the new names.
    for name in ("seepage_concentration", "other_concentration"):
        add(
            new_result,
            text_item(
                name,
                get_text(old_result, name),
                get_item(old_result, name),
            ),
        )

    # Year.
    old_year = get_choice(old_result, "year_of_measurement")
    if old_year:
        add(
            new_result,
            choice_item(
                "year_of_concern",
                [YEAR_MAP.get(old_year, old_year)],
                get_item(old_result, "year_of_measurement"),
            ),
        )

    # Month. Actual months and Unknown map directly. The old
    # "Several months (specify)" choice has no direct equivalent.
    old_months = get_choices(old_result, "month_of_measurement")
    if old_months:
        if "Several months (specify)" in old_months:
            needs_manual_review = True
            old_months = [
                month
                for month in old_months
                if month != "Several months (specify)"
            ]

        new_months = [
            MONTH_MAP.get(month, month)
            for month in old_months
        ]
        if "unknown" in new_months and len(new_months) > 1:
            new_months.remove("unknown")

        add(
            new_result,
            choice_item(
                "month_of_concern",
                new_months,
                get_item(old_result, "month_of_measurement"),
            ),
        )

    # These fields already use the new names.
    for name in ("date_details", "notes"):
        add(
            new_result,
            text_item(
                name,
                get_text(old_result, name),
                get_item(old_result, name),
            ),
        )

    return new_result, needs_manual_review, old_measurement or ""


def migrate_container(container):
    """Migrate one annotation or saved draft."""
    new_result, needs_review, old_measurement = migrate_result(
        container.get("result", [])
    )
    container["result"] = new_result

    if "result_count" in container:
        container["result_count"] = len(new_result)

    return needs_review, old_measurement


def migrate_tasks(tasks):
    migrated = copy.deepcopy(tasks)

    for task in migrated:
        task_needs_review = False
        old_measurement_name = ""

        for annotation in task.get("annotations", []):
            needs_review, old_measurement = migrate_container(annotation)
            task_needs_review |= needs_review
            old_measurement_name = (
                old_measurement_name or old_measurement
            )

        # Keep any saved drafts compatible with the new interface.
        for draft in task.get("drafts", []):
            migrate_container(draft)

        data = task.setdefault("data", {})
        data["needs_manual_review"] = task_needs_review

        if task_needs_review and old_measurement_name:
            data["old_measurement_name"] = old_measurement_name
        else:
            data.pop("old_measurement_name", None)

    return migrated


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        tasks = json.load(file)

    migrated = migrate_tasks(tasks)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(migrated, file, ensure_ascii=False, indent=2)

    review_count = sum(
        task.get("data", {}).get("needs_manual_review", False)
        for task in migrated
    )

    print(f"Wrote {len(migrated)} tasks to {OUTPUT_PATH}")
    print(f"Tasks requiring manual review: {review_count}")


if __name__ == "__main__":
    main()
