from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.etree import ElementTree
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "附件.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "converted_data"
CSV_DIR = OUTPUT_DIR / "csv"
JSON_DIR = OUTPUT_DIR / "json"
IMAGE_DIR = OUTPUT_DIR / "images"
OVERVIEW_FILE = OUTPUT_DIR / "data_overview.md"

REL_NS = {"rel": "http://schemas.openxmlformats.org/package/2006/relationships"}
MAIN_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def safe_sheet_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_")


def normalize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def dataframe_preview(df: pd.DataFrame, rows: int = 5) -> str:
    if df.empty:
        return "空表"
    preview = df.head(rows).copy()
    preview = preview.map(normalize_value)
    return dataframe_to_markdown(preview)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "空表"

    columns = [str(column) for column in df.columns]
    table = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]

    for row in df.itertuples(index=False, name=None):
        cells = []
        for value in row:
            normalized = normalize_value(value)
            text = "" if normalized is None else str(normalized)
            cells.append(text.replace("\n", " ").replace("|", "\\|"))
        table.append("| " + " | ".join(cells) + " |")

    return "\n".join(table)


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        non_null = int(series.notna().sum())
        missing = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        sample_values = [normalize_value(v) for v in series.dropna().head(3).tolist()]

        summary: dict[str, Any] = {
            "字段": str(column),
            "类型": str(series.dtype),
            "非空数": non_null,
            "缺失数": missing,
            "缺失率": f"{missing / len(df):.2%}" if len(df) else "0.00%",
            "唯一值数": unique_count,
            "样例值": ", ".join(map(str, sample_values)),
        }

        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            summary.update(
                {
                    "最小值": normalize_value(numeric.min()),
                    "最大值": normalize_value(numeric.max()),
                    "均值": normalize_value(numeric.mean()),
                    "标准差": normalize_value(numeric.std()),
                }
            )

        rows.append(summary)

    return pd.DataFrame(rows)


def write_json(df: pd.DataFrame, path: Path) -> None:
    records = [
        {str(key): normalize_value(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def read_xml(zip_file: ZipFile, name: str) -> ElementTree.Element | None:
    try:
        return ElementTree.fromstring(zip_file.read(name))
    except KeyError:
        return None


def relationship_targets(zip_file: ZipFile, rel_path: str) -> dict[str, str]:
    root = read_xml(zip_file, rel_path)
    if root is None:
        return {}

    targets: dict[str, str] = {}
    for rel in root.findall("rel:Relationship", REL_NS):
        rel_id = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rel_id and target:
            targets[rel_id] = target
    return targets


def extract_sheet_images() -> dict[str, list[Path]]:
    image_map: dict[str, list[Path]] = {}
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    with ZipFile(INPUT_FILE) as zip_file:
        workbook_root = read_xml(zip_file, "xl/workbook.xml")
        if workbook_root is None:
            return image_map

        workbook_rels = relationship_targets(zip_file, "xl/_rels/workbook.xml.rels")
        for sheet in workbook_root.findall("main:sheets/main:sheet", MAIN_NS):
            sheet_name = sheet.attrib["name"]
            sheet_rel_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
            sheet_target = workbook_rels.get(sheet_rel_id)
            if not sheet_target:
                continue

            sheet_path = f"xl/{sheet_target}"
            sheet_number = Path(sheet_path).stem
            sheet_rel_path = f"xl/worksheets/_rels/{sheet_number}.xml.rels"
            sheet_rels = relationship_targets(zip_file, sheet_rel_path)
            drawing_targets = [
                target
                for target in sheet_rels.values()
                if target.startswith("../drawings/")
            ]

            for drawing_target in drawing_targets:
                drawing_name = Path(drawing_target).name
                drawing_rel_path = f"xl/drawings/_rels/{drawing_name}.rels"
                drawing_rels = relationship_targets(zip_file, drawing_rel_path)

                for image_target in drawing_rels.values():
                    if not image_target.startswith("../media/"):
                        continue
                    image_name = Path(image_target).name
                    source_path = f"xl/media/{image_name}"
                    suffix = Path(image_name).suffix
                    output_name = f"{safe_sheet_name(sheet_name)}{suffix}"
                    output_path = IMAGE_DIR / output_name
                    output_path.write_bytes(zip_file.read(source_path))
                    image_map.setdefault(sheet_name, []).append(output_path)

    return image_map


def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"找不到输入文件: {INPUT_FILE}")

    CSV_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    image_map = extract_sheet_images()

    workbook = pd.ExcelFile(INPUT_FILE, engine="openpyxl")
    overview_lines = [
        "# 数据概览",
        "",
        f"- 来源文件：`{INPUT_FILE.relative_to(PROJECT_ROOT)}`",
        f"- 工作表数量：{len(workbook.sheet_names)}",
        f"- 工作表：{', '.join(f'`{name}`' for name in workbook.sheet_names)}",
        "",
    ]

    for sheet_name in workbook.sheet_names:
        df = pd.read_excel(workbook, sheet_name=sheet_name)
        output_name = safe_sheet_name(sheet_name) or "sheet"
        csv_path = CSV_DIR / f"{output_name}.csv"
        json_path = JSON_DIR / f"{output_name}.json"

        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        write_json(df, json_path)

        duplicate_rows = int(df.duplicated().sum())
        empty_rows = int(df.isna().all(axis=1).sum())
        empty_columns = int(df.isna().all(axis=0).sum())
        summary = column_summary(df)

        overview_lines.extend(
            [
                f"## 工作表：{sheet_name}",
                "",
                f"- 行数：{len(df)}",
                f"- 列数：{len(df.columns)}",
                f"- 重复行数：{duplicate_rows}",
                f"- 全空行数：{empty_rows}",
                f"- 全空列数：{empty_columns}",
                f"- CSV 导出：`{csv_path.relative_to(PROJECT_ROOT)}`",
                f"- JSON 导出：`{json_path.relative_to(PROJECT_ROOT)}`",
                *[
                    f"- 图片导出：`{image_path.relative_to(PROJECT_ROOT)}`"
                    for image_path in image_map.get(sheet_name, [])
                ],
                "",
                "### 字段概览",
                "",
                dataframe_to_markdown(summary),
                "",
                "### 前 5 行预览",
                "",
                dataframe_preview(df),
                "",
            ]
        )

    OVERVIEW_FILE.write_text("\n".join(overview_lines), encoding="utf-8")
    print(f"已生成数据概览: {OVERVIEW_FILE}")
    print(f"已导出 CSV: {CSV_DIR}")
    print(f"已导出 JSON: {JSON_DIR}")


if __name__ == "__main__":
    main()
