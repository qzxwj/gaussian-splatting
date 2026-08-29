"""Shared parsers for the final four-scene codec comparison."""

import json
import re


CELLCOLOR_RE = re.compile(r"\\cellcolor\{[^}]+\}\{([^}]+)\}")
CITEP_RE = re.compile(r"~?\\citep\{[^}]+\}")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\*?")
VENUE_RE = re.compile(r"\s*\([^)]*'\d+\)\s*$")
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.\d+|\d+)")


def _clean_method_name(raw):
    text = CELLCOLOR_RE.sub(r"\1", raw)
    text = CITEP_RE.sub("", text).replace("~", " ")
    text = LATEX_CMD_RE.sub("", text)
    text = re.sub(r"[{}]", "", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\n\r\\")
    return VENUE_RE.sub("", text).strip()


def extract_labeled_table(tex, label):
    marker = r"\label{" + label + "}"
    index = tex.find(marker)
    if index < 0:
        raise ValueError("label not found: {}".format(label))
    begin = tex.rfind(r"\begin{table", 0, index)
    end = tex.find(r"\end{table", index)
    if begin < 0 or end < 0:
        raise ValueError("invalid table environment: {}".format(label))
    return tex[begin:end]


def parse_table_rows(table_tex, n_values=10):
    begin = table_tex.find(r"\begin{tabular}")
    end = table_tex.find(r"\end{tabular}")
    if begin < 0 or end < 0:
        raise ValueError("no tabular environment")
    rows, buffered = [], []
    for line in table_tex[begin:end].splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith((r"\begin{tabular}", r"\end{tabular}", r"\cmidrule")):
            continue
        if stripped in (r"\toprule", r"\midrule", r"\bottomrule") or r"\multicolumn" in stripped or r"\multirow" in stripped or r"\textit{" in stripped:
            continue
        buffered.append(stripped)
        joined = " ".join(buffered)
        if r"\\" not in joined:
            continue
        row_text, buffered = joined.split(r"\\", 1)[0], []
        if "&" not in row_text:
            continue
        parts = row_text.split("&")
        name = _clean_method_name(parts[0])
        numbers = []
        for part in parts[1:]:
            match = NUMBER_RE.search(CELLCOLOR_RE.sub(r"\1", part))
            if match:
                numbers.append(float(match.group()))
        if name and len(numbers) >= n_values:
            rows.append((name, numbers[:n_values]))
    return rows


def metrics_from_five(values):
    return dict(zip(("PSNR", "SSIM", "LPIPS", "Size_MB", "FPS"), values))


def load_tex_baselines(path):
    with open(path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    full = {}
    for name, values in parse_table_rows(extract_labeled_table(tex, "tab:tandt_full"), 10):
        full[name] = {"train": metrics_from_five(values[:5]), "truck": metrics_from_five(values[5:])}
    averages = {}
    for name, values in parse_table_rows(extract_labeled_table(tex, "tab:comparison_tandt_db"), 10):
        averages[name] = metrics_from_five(values[:5])
    return full, averages


def load_db_tex(path):
    with open(path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    result = {}
    for name, values in parse_table_rows(extract_labeled_table(tex, "tab:db_full"), 10):
        result[name] = {"drjohnson": metrics_from_five(values[:5]), "playroom": metrics_from_five(values[5:])}
    return result


def load_avg_both(path):
    with open(path, "r", encoding="utf-8") as handle:
        tex = handle.read()
    tandt, blending = {}, {}
    for name, values in parse_table_rows(extract_labeled_table(tex, "tab:comparison_tandt_db"), 10):
        tandt[name] = metrics_from_five(values[:5])
        blending[name] = metrics_from_five(values[5:])
    return tandt, blending


def load_compression_eval(path):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    size = data.get("bitstream_mb")
    if size is None:
        size = float(data["bitstream_bytes"]) / (1024.0 * 1024.0)
    return {
        "PSNR": float(data["PSNR"]),
        "SSIM": float(data["SSIM"]),
        "LPIPS": float(data["LPIPS"]),
        "Size_MB": float(size),
        "FPS": float(data["FPS"]) if data.get("FPS") is not None else None,
        "path": path,
        "n_gaussians": data.get("n_gaussians"),
        "method": data.get("method"),
    }


def mean_metrics(a, b):
    return {
        key: None if a.get(key) is None or b.get(key) is None else 0.5 * (float(a[key]) + float(b[key]))
        for key in ("PSNR", "SSIM", "LPIPS", "Size_MB", "FPS")
    }


def pick(table, name):
    if name in table:
        return name, table[name]
    for key in table:
        if key.startswith(name + " "):
            return key, table[key]
    return None, None
