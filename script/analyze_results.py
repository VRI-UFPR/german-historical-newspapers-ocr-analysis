import argparse
import csv
import re
import statistics
import unicodedata
import xml.etree.ElementTree as ET

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rapidfuzz.distance import Levenshtein


# paths and models

PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_DIR / "results"
MANIFEST_PATH = PROJECT_DIR / "manifest.txt"
GROUND_TRUTH_DIR = PROJECT_DIR / "annotations"

DEVICES = ("gpu", "cpu")

MODELS = {
    "cala_deep3_fraktur19": {
        "name": "Calamari deep3_fraktur19",
        "folder": "OCR-D-OCR-CALA-DEEP3-FRAKTUR19",
    },
    "cala_deep3_fraktur_hist": {
        "name": "Calamari deep3_fraktur-hist",
        "folder": "OCR-D-OCR-CALA-DEEP3-FRAKTUR-HIST",
    },
    "tess_frak2021": {
        "name": "Tesseract frak2021",
        "folder": "OCR-D-OCR-TESS-FRAK2021",
    },
    "tess_deu_latf": {
        "name": "Tesseract deu_latf",
        "folder": "OCR-D-OCR-TESS-DEU-LATF",
    },
    "kraken_austrian": {
        "name": "Kraken austriannewspapers",
        "folder": "OCR-D-OCR-KRAKEN-AUSTRIAN",
    },
    "kraken_digitue": {
        "name": "Kraken digitue",
        "folder": "OCR-D-OCR-KRAKEN-DIGITUE",
    },
}


# read files

def read_manifest(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    page_ids = []
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            value = line.strip()
            if value and not value.startswith("#"):
                page_ids.append(Path(value).stem)

    # remove duplicates
    return list(dict.fromkeys(page_ids))


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def build_xml_index(directory):
    # uses hashmap for efficiency
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    index = defaultdict(list)
    for path in directory.rglob("*.xml"):
        index[path.stem].append(path)

    return index


def find_page_xml(index, page_id, expected_name=None):
    if expected_name:
        exact_path = expected_name
        if exact_path.exists():
            return exact_path

    matches = []
    for stem, paths in index.items():
        if stem == page_id or stem.endswith("_" + page_id):
            matches.extend(paths)

    if not matches:
        return None

    return matches[0]


# extract PAGE-XML

def local_name(tag):
    # removes namespace from XML tag
    return tag.rsplit("}", 1)[-1]


def line_reading_order(line):
    # gets readingOrder if it exists
    custom = line.attrib.get("custom", "")
    match = re.search(r"readingOrder\s*\{\s*index\s*:\s*(\d+)", custom)
    return int(match.group(1)) if match else None


def get_line_text(line):
    # gets text line
    alternatives = []

    for element in line:
        if local_name(element.tag) != "TextEquiv":
            continue

        text = ""
        for child in element:
            if local_name(child.tag) == "Unicode":
                text = child.text or ""
                break

        index = element.attrib.get("index")
        confidence = element.attrib.get("conf")

        try:
            index = int(index) if index is not None else None
        except ValueError:
            index = None

        try:
            confidence = float(confidence) if confidence is not None else None
        except ValueError:
            confidence = None

        alternatives.append((index, confidence, text))

    if not alternatives:
        return ""

    indexed = [item for item in alternatives if item[0] is not None]
    if indexed:
        return min(indexed, key=lambda item: item[0])[2]

    confident = [item for item in alternatives if item[1] is not None]
    if confident:
        return max(confident, key=lambda item: item[1])[2]

    return alternatives[0][2]


def extract_page_text(xml_path):
    # whole page text extracted
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as error:
        raise ValueError(f"XML inválido: {xml_path}") from error

    region_order = {}
    for position, element in enumerate(root.iter()):
        if local_name(element.tag) == "RegionRefIndexed":
            region_id = element.attrib.get("regionRef")
            index = element.attrib.get("index")
            if region_id is not None:
                try:
                    region_order[region_id] = int(index)
                except (TypeError, ValueError):
                    region_order[region_id] = position

    regions = [
        element for element in root.iter()
        if local_name(element.tag) == "TextRegion"
    ]

    if regions:
        indexed_regions = list(enumerate(regions))
        indexed_regions.sort(
            key=lambda item: (
                region_order.get(item[1].attrib.get("id"), 10**9 + item[0]),
                item[0],
            )
        )

        lines_in_order = []
        for _, region in indexed_regions:
            region_lines = [
                (position, line)
                for position, line in enumerate(region.iter())
                if local_name(line.tag) == "TextLine"
            ]

            region_lines.sort(
                key=lambda item: (
                    line_reading_order(item[1])
                    if line_reading_order(item[1]) is not None
                    else 10**9 + item[0],
                    item[0],
                )
            )
            lines_in_order.extend(line for _, line in region_lines)
    else:
        lines_in_order = [
            element for element in root.iter()
            if local_name(element.tag) == "TextLine"
        ]

    lines = [get_line_text(line) for line in lines_in_order]

    return " ".join(lines), len(lines)


def normalize_text(text):
    # NFC normalization
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip()


# CER, WER and error analysis

def edit_counts(reference, prediction):
    # count substitutions, insertions and deletions using Levenshtein
    operations = Levenshtein.editops(reference, prediction)

    substitutions = 0
    insertions = 0
    deletions = 0
    confusions = Counter()

    for operation in operations:
        if operation.tag == "replace":
            substitutions += 1
            if isinstance(reference, str):
                ref_char = reference[operation.src_pos]
                pred_char = prediction[operation.dest_pos]
                confusions[(ref_char, pred_char)] += 1

        elif operation.tag == "insert":
            insertions += 1
            if isinstance(reference, str):
                pred_char = prediction[operation.dest_pos]
                confusions[("∅", pred_char)] += 1

        elif operation.tag == "delete":
            deletions += 1
            if isinstance(reference, str):
                ref_char = reference[operation.src_pos]
                confusions[(ref_char, "∅")] += 1

    return {
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
        "errors": substitutions + insertions + deletions,
        "confusions": confusions,
    }


def calculate_metrics(reference, prediction):
    char_errors = edit_counts(reference, prediction)

    reference_words = reference.split()
    prediction_words = prediction.split()
    word_errors = edit_counts(reference_words, prediction_words)

    char_count = len(reference)
    word_count = len(reference_words)

    cer = char_errors["errors"] / char_count if char_count else None
    wer = word_errors["errors"] / word_count if word_count else None

    return {
        "reference_characters": char_count,
        "reference_words": word_count,
        "char_substitutions": char_errors["substitutions"],
        "char_insertions": char_errors["insertions"],
        "char_deletions": char_errors["deletions"],
        "char_errors": char_errors["errors"],
        "CER": cer,
        "word_substitutions": word_errors["substitutions"],
        "word_insertions": word_errors["insertions"],
        "word_deletions": word_errors["deletions"],
        "word_errors": word_errors["errors"],
        "WER": wer,
        "confusions": char_errors["confusions"],
    }


def mean(values):
    return statistics.mean(values) if values else None


def quartile(values, fraction):
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return {
        0.25: quartiles[0],
        0.50: quartiles[1],
        0.75: quartiles[2],
    }[fraction]


# resources usage and execution time

def parse_number(value):
    if value is None:
        return None
    value = str(value).strip().replace("%", "")
    if value in {"", "--", "-"}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def parse_memory_gib(value):
    # converts to GiB
    if not value or value.strip().startswith("--"):
        return None

    match = re.search(r"([0-9.]+)\s*(GiB|MiB|KiB|B)", value)
    if not match:
        return None

    amount = float(match.group(1))
    unit = match.group(2)
    factors = {
        "GiB": 1,
        "MiB": 1 / 1024,
        "KiB": 1 / (1024 ** 2),
        "B": 1 / (1024 ** 3),
    }
    return amount * factors[unit]


def parse_timestamp(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def get_execution_info(results_rows):
    info = {}
    for row in results_rows:
        script_name = (row.get("script") or "").strip()
        if not script_name:
            continue

        device = (row.get("device") or "cpu").strip().lower()
        info[(device, script_name)] = {
            "start": parse_timestamp(row.get("start_time")),
            "end": parse_timestamp(row.get("end_time")),
            "wall_time_seconds": parse_number(row.get("wall_time_seconds")),
            "exit_code": row.get("exit_code", ""),
        }
    return info


def summarize_resources(execution, resource_rows):
    start = execution.get("start")
    end = execution.get("end")

    if start is None or end is None:
        return {}

    samples = []
    containers = set()

    for row in resource_rows:
        timestamp = parse_timestamp(row.get("timestamp"))
        if timestamp is None or not (start <= timestamp < end):
            continue

        cpu = parse_number(row.get("cpu_percent"))
        memory = parse_memory_gib(row.get("memory_usage"))
        memory_percent = parse_number(row.get("memory_percent"))

        if cpu is None and memory is None and memory_percent is None:
            continue

        samples.append((cpu, memory, memory_percent))
        container = (row.get("container") or "").strip()
        if container and container != "--":
            containers.add(container)

    cpu_values = [sample[0] for sample in samples if sample[0] is not None]
    memory_values = [sample[1] for sample in samples if sample[1] is not None]
    memory_percent_values = [
        sample[2] for sample in samples if sample[2] is not None
    ]

    return {
        "resource_samples": len(samples),
        "containers": "; ".join(sorted(containers)),
        "average_cpu_percent": mean(cpu_values),
        "peak_cpu_percent": max(cpu_values) if cpu_values else None,
        "average_memory_gib": mean(memory_values),
        "peak_memory_gib": max(memory_values) if memory_values else None,
        "average_memory_percent": mean(memory_percent_values),
        "peak_memory_percent": (
            max(memory_percent_values) if memory_percent_values else None
        ),
    }


def summarize_gpu_resources(execution, gpu_resource_rows):
    start = execution.get("start")
    end = execution.get("end")

    if start is None or end is None or not gpu_resource_rows:
        return {}

    samples = []
    gpu_names = set()

    for row in gpu_resource_rows:
        timestamp = parse_timestamp(row.get("timestamp"))
        if timestamp is None or not (start <= timestamp < end):
            continue

        gpu_util = parse_number(row.get("gpu_util_percent"))
        mem_used_mib = parse_number(row.get("memory_used_mib"))
        mem_used_gib = mem_used_mib / 1024 if mem_used_mib is not None else None
        mem_util = parse_number(row.get("memory_util_percent"))
        power_w = parse_number(row.get("power_draw_w"))
        temp_c = parse_number(row.get("temperature_c"))

        if (
            gpu_util is None
            and mem_used_gib is None
            and mem_util is None
            and power_w is None
            and temp_c is None
        ):
            continue

        samples.append((gpu_util, mem_used_gib, mem_util, power_w, temp_c))
        gpu_name = (row.get("gpu_name") or "").strip()
        if gpu_name and gpu_name != "--":
            gpu_names.add(gpu_name)

    gpu_util_values = [s[0] for s in samples if s[0] is not None]
    mem_gib_values = [s[1] for s in samples if s[1] is not None]
    mem_util_values = [s[2] for s in samples if s[2] is not None]
    power_values = [s[3] for s in samples if s[3] is not None]
    temp_values = [s[4] for s in samples if s[4] is not None]

    return {
        "gpu_resource_samples": len(samples),
        "gpu_names": "; ".join(sorted(gpu_names)),
        "average_gpu_util_percent": mean(gpu_util_values),
        "peak_gpu_util_percent": max(gpu_util_values) if gpu_util_values else None,
        "average_gpu_memory_gib": mean(mem_gib_values),
        "peak_gpu_memory_gib": max(mem_gib_values) if mem_gib_values else None,
        "average_gpu_memory_util_percent": mean(mem_util_values),
        "peak_gpu_memory_util_percent": (
            max(mem_util_values) if mem_util_values else None
        ),
        "average_gpu_power_w": mean(power_values),
        "peak_gpu_power_w": max(power_values) if power_values else None,
        "average_gpu_temp_c": mean(temp_values),
        "peak_gpu_temp_c": max(temp_values) if temp_values else None,
    }


def discover_model_runs(output_root):
    runs = []
    has_device_dirs = any((output_root / device).is_dir() for device in DEVICES)

    if has_device_dirs:
        for device in DEVICES:
            device_dir = output_root / device
            if not device_dir.is_dir():
                continue
            for model_key, model in MODELS.items():
                folder = device_dir / model["folder"]
                if folder.is_dir():
                    runs.append((device, model_key, model, folder))
    else:
        # Backward compatibility with flat output/ directories (CPU-only runs)
        for model_key, model in MODELS.items():
            folder = output_root / model["folder"]
            if folder.is_dir():
                runs.append(("cpu", model_key, model, folder))

    return runs


# Exporting

def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize_models(page_rows, model_runs):
    summaries = []

    for device, model_key, model, _ in model_runs:
        rows = [
            row for row in page_rows
            if row["device"] == device and row["model_key"] == model_key
        ]
        if not rows:
            continue

        reference_characters = sum(row["reference_characters"] for row in rows)
        reference_words = sum(row["reference_words"] for row in rows)
        char_errors = sum(row["char_errors"] for row in rows)
        word_errors = sum(row["word_errors"] for row in rows)

        cer_values = [row["CER"] for row in rows if row["CER"] is not None]
        wer_values = [row["WER"] for row in rows if row["WER"] is not None]

        summaries.append({
            "model": model["name"],
            "device": device,
            "pages_evaluated": len(rows),
            "corpus_CER": char_errors / reference_characters
            if reference_characters else None,
            "mean_page_CER": mean(cer_values),
            "median_page_CER": statistics.median(cer_values) if cer_values else None,
            "std_page_CER": statistics.stdev(cer_values) if len(cer_values) > 1 else 0,
            "min_page_CER": min(cer_values) if cer_values else None,
            "q1_page_CER": quartile(cer_values, 0.25),
            "q3_page_CER": quartile(cer_values, 0.75),
            "max_page_CER": max(cer_values) if cer_values else None,
            "corpus_WER": word_errors / reference_words if reference_words else None,
            "mean_page_WER": mean(wer_values),
            "median_page_WER": statistics.median(wer_values) if wer_values else None,
            "std_page_WER": statistics.stdev(wer_values) if len(wer_values) > 1 else 0,
            "reference_characters": reference_characters,
            "reference_words": reference_words,
            "char_substitutions": sum(row["char_substitutions"] for row in rows),
            "char_insertions": sum(row["char_insertions"] for row in rows),
            "char_deletions": sum(row["char_deletions"] for row in rows),
            "word_substitutions": sum(row["word_substitutions"] for row in rows),
            "word_insertions": sum(row["word_insertions"] for row in rows),
            "word_deletions": sum(row["word_deletions"] for row in rows),
        })

    return summaries


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze OCR experiment results (GPU and CPU)."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=str(DEFAULT_RESULTS_DIR),
        help="Path to the results directory (default: ./results)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir).resolve()
    output_dir = results_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    page_ids = read_manifest(MANIFEST_PATH)
    results_rows = read_csv(results_dir / "results.csv")
    resource_rows = read_csv(results_dir / "resource_usage.csv")

    gpu_resource_path = results_dir / "gpu_resource_usage.csv"
    gpu_resource_rows = (
        read_csv(gpu_resource_path) if gpu_resource_path.exists() else []
    )

    print(f"Results directory: {results_dir}")
    print(f"Pages used: {len(page_ids)}")
    print("Indexing GT pages...")
    ground_truth_index = build_xml_index(GROUND_TRUTH_DIR)

    model_runs = discover_model_runs(results_dir / "output")
    if not model_runs:
        raise FileNotFoundError(
            f"No model output directories found under {results_dir / 'output'}"
        )

    prediction_indexes = {}
    for device, model_key, model, folder in model_runs:
        print(f" Indexing [{device.upper()}] {model['name']}...")
        prediction_indexes[(device, model_key)] = build_xml_index(folder)

    execution_info = get_execution_info(results_rows)

    page_rows = []
    missing_rows = []
    confusion_totals = Counter()

    for page_number, page_id in enumerate(page_ids, start=1):
        print(f"[{page_number}/{len(page_ids)}] {page_id}")

        gt_path = find_page_xml(ground_truth_index, page_id)
        if gt_path is None:
            missing_rows.append({
                "page_id": page_id,
                "file": "ground truth",
                "device": "",
                "reason": "PAGE-XML not found",
            })
            continue

        try:
            gt_text, gt_line_count = extract_page_text(gt_path)
            gt_text = normalize_text(gt_text)
        except ValueError as error:
            missing_rows.append({
                "page_id": page_id,
                "file": "ground truth",
                "device": "",
                "reason": str(error),
            })
            continue

        for device, model_key, model, prediction_folder in model_runs:
            expected_name = (
                prediction_folder
                / f"{model['folder']}_annotations_{page_id}.xml"
            )
            pred_path = find_page_xml(
                prediction_indexes[(device, model_key)],
                page_id,
                expected_name=expected_name,
            )

            if pred_path is None:
                missing_rows.append({
                    "page_id": page_id,
                    "file": model["name"],
                    "device": device,
                    "reason": "PAGE-XML not found",
                })
                continue

            try:
                pred_text, pred_line_count = extract_page_text(pred_path)
                pred_text = normalize_text(pred_text)
            except ValueError as error:
                missing_rows.append({
                    "page_id": page_id,
                    "file": model["name"],
                    "device": device,
                    "reason": str(error),
                })
                continue

            metrics = calculate_metrics(gt_text, pred_text)

            page_rows.append({
                "page_id": page_id,
                "model_key": model_key,
                "model": model["name"],
                "device": device,
                "gt_lines": gt_line_count,
                "prediction_lines": pred_line_count,
                **{key: value for key, value in metrics.items() if key != "confusions"},
            })

            for (reference_char, predicted_char), count in metrics["confusions"].items():
                confusion_totals[
                    (model["name"], device, reference_char, predicted_char)
                ] += count

    if not page_rows:
        raise RuntimeError(
            "Pages not found"
        )

    print("Calculating summaries...")
    model_summary = summarize_models(page_rows, model_runs)

    # Page difficult (average per unique model first so GPU+CPU models aren't double-weighted)
    page_model_cers = defaultdict(lambda: defaultdict(list))
    for row in page_rows:
        if row["CER"] is not None:
            page_model_cers[row["page_id"]][row["model_key"]].append(row["CER"])

    difficulty_rows = []
    for page_id, model_cers in page_model_cers.items():
        per_model_values = [mean(values) for values in model_cers.values()]
        difficulty_rows.append({
            "page_id": page_id,
            "models_available": len(per_model_values),
            "mean_CER_across_models": mean(per_model_values),
            "median_CER_across_models": statistics.median(per_model_values),
        })
    difficulty_rows.sort(
        key=lambda row: row["mean_CER_across_models"],
        reverse=True,
    )

    confusion_rows = [
        {
            "model": model,
            "device": device,
            "reference_character": reference_char,
            "recognized_character": predicted_char,
            "count": count,
        }
        for (model, device, reference_char, predicted_char), count
        in confusion_totals.most_common()
    ]

    execution_keys = []
    seen_keys = set()
    for device in DEVICES:
        for model_key in MODELS:
            key = (device, model_key)
            if key in execution_info or key in prediction_indexes:
                execution_keys.append(key)
                seen_keys.add(key)
    for key in execution_info:
        if key not in seen_keys:
            execution_keys.append(key)

    execution_summary = []
    for device, model_key in execution_keys:
        model_name = (
            MODELS[model_key]["name"] if model_key in MODELS else model_key
        )
        execution = execution_info.get((device, model_key), {})
        resources = summarize_resources(execution, resource_rows)
        gpu_resources = summarize_gpu_resources(execution, gpu_resource_rows)

        wall_time = execution.get("wall_time_seconds")
        execution_summary.append({
            "model": model_name,
            "device": device,
            "script": model_key,
            "start_time": execution.get("start"),
            "end_time": execution.get("end"),
            "wall_time_seconds": wall_time,
            "wall_time_minutes": wall_time / 60 if wall_time is not None else None,
            "exit_code": execution.get("exit_code"),
            **resources,
            **gpu_resources,
        })

    write_csv(
        output_dir / "model_summary.csv",
        model_summary,
        [
            "model", "device", "pages_evaluated",
            "corpus_CER", "mean_page_CER", "median_page_CER",
            "std_page_CER", "min_page_CER", "q1_page_CER",
            "q3_page_CER", "max_page_CER",
            "corpus_WER", "mean_page_WER", "median_page_WER",
            "std_page_WER",
            "reference_characters", "reference_words",
            "char_substitutions", "char_insertions", "char_deletions",
            "word_substitutions", "word_insertions", "word_deletions",
        ],
    )

    write_csv(
        output_dir / "page_metrics.csv",
        page_rows,
        [
            "page_id", "model", "device", "gt_lines", "prediction_lines",
            "reference_characters", "reference_words",
            "char_substitutions", "char_insertions", "char_deletions",
            "char_errors", "CER",
            "word_substitutions", "word_insertions", "word_deletions",
            "word_errors", "WER",
        ],
    )

    write_csv(
        output_dir / "page_difficulty.csv",
        difficulty_rows,
        [
            "page_id", "models_available",
            "mean_CER_across_models", "median_CER_across_models",
        ],
    )

    write_csv(
        output_dir / "character_confusions.csv",
        confusion_rows,
        ["model", "device", "reference_character", "recognized_character", "count"],
    )

    write_csv(
        output_dir / "execution_summary.csv",
        execution_summary,
        [
            "model", "device", "script", "start_time", "end_time",
            "wall_time_seconds", "wall_time_minutes", "exit_code",
            "resource_samples", "containers",
            "average_cpu_percent", "peak_cpu_percent",
            "average_memory_gib", "peak_memory_gib",
            "average_memory_percent", "peak_memory_percent",
            "gpu_resource_samples", "gpu_names",
            "average_gpu_util_percent", "peak_gpu_util_percent",
            "average_gpu_memory_gib", "peak_gpu_memory_gib",
            "average_gpu_memory_util_percent", "peak_gpu_memory_util_percent",
            "average_gpu_power_w", "peak_gpu_power_w",
            "average_gpu_temp_c", "peak_gpu_temp_c",
        ],
    )

    write_csv(
        output_dir / "missing_files.csv",
        missing_rows,
        ["page_id", "file", "device", "reason"],
    )

    print("\nAnalysis done.")
    print(f"Results save in: {output_dir}")
    print(f"Pages evaluated: {len(page_rows)}")
    print(f"Invalid files: {len(missing_rows)}")
    print("\nFiles generated:")
    print(" - model_summary.csv")
    print(" - page_metrics.csv")
    print(" - page_difficulty.csv")
    print(" - character_confusions.csv")
    print(" - execution_summary.csv")
    print(" - missing_files.csv")


if __name__ == "__main__":
    main()
