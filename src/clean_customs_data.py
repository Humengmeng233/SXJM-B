from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "附件.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "processed_data"
IMAGE_EXTRACT_DIR = PROJECT_ROOT / "outputs" / "converted_data" / "image_extracts"
SHEET_NAME = "氦气海关进口数据"


def normalize_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def parse_year(value: Any) -> tuple[int | None, str]:
    text = str(value).strip()
    match = re.match(r"^(\d{4})(?:\((.+)\))?$", text)
    if not match:
        return None, text
    year = int(match.group(1))
    period = match.group(2) or "全年"
    return year, period


def to_number(value: Any) -> float | None:
    if pd.isna(value):
        return None
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    return float(number)


def parse_block(df: pd.DataFrame, start_row: int, start_col: int, threshold: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    row = start_row + 2

    while row < len(df):
        year_label = df.iat[row, start_col]
        trade_type = df.iat[row, start_col + 1]
        if pd.isna(year_label) or pd.isna(trade_type):
            break

        year, period = parse_year(year_label)
        weight_kg = to_number(df.iat[row, start_col + 2])
        volume_m3 = to_number(df.iat[row, start_col + 3])
        value_cny = to_number(df.iat[row, start_col + 4])
        value_usd = to_number(df.iat[row, start_col + 5])

        records.append(
            {
                "阈值": threshold,
                "年份标签": str(year_label).strip(),
                "年份": year,
                "时期": period,
                "进出口": str(trade_type).strip(),
                "重量_kg": weight_kg,
                "体积_m3": volume_m3,
                "人民币": value_cny,
                "美元": value_usd,
                "人民币_元每m3": value_cny / volume_m3 if value_cny and volume_m3 else None,
                "美元_美元每m3": value_usd / volume_m3 if value_usd and volume_m3 else None,
                "人民币_元每kg": value_cny / weight_kg if value_cny and weight_kg else None,
                "美元_美元每kg": value_usd / weight_kg if value_usd and weight_kg else None,
                "来源工作表": SHEET_NAME,
            }
        )
        row += 1

    return records


def parse_customs_sheet() -> pd.DataFrame:
    df = pd.read_excel(INPUT_FILE, sheet_name=SHEET_NAME, header=None, engine="openpyxl")
    all_records: list[dict[str, Any]] = []

    for row_idx, row in df.iterrows():
        for col_idx, value in row.items():
            if not isinstance(value, str) or not value.startswith("重量>"):
                continue
            all_records.extend(parse_block(df, row_idx, col_idx, value.strip()))

    result = pd.DataFrame(all_records)
    if not result.empty:
        result = result.drop_duplicates().sort_values(["阈值", "进出口", "年份标签"]).reset_index(drop=True)
    return result


def write_json(df: pd.DataFrame, path: Path) -> None:
    records = [
        {str(key): normalize_value(value) for key, value in row.items()}
        for row in df.to_dict(orient="records")
    ]
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "空表"

    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in df.itertuples(index=False, name=None):
        values = ["" if pd.isna(value) else str(value) for value in row]
        lines.append("| " + " | ".join(value.replace("|", "\\|") for value in values) + " |")
    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_EXTRACT_DIR.mkdir(parents=True, exist_ok=True)

    customs = parse_customs_sheet()
    output_csv = OUTPUT_DIR / "氦气海关进出口数据_清洗长表.csv"
    output_json = OUTPUT_DIR / "氦气海关进出口数据_清洗长表.json"
    image_csv = IMAGE_EXTRACT_DIR / "氦气海关进口数据_图片对应数据.csv"
    image_json = IMAGE_EXTRACT_DIR / "氦气海关进口数据_图片对应数据.json"
    note_path = IMAGE_EXTRACT_DIR / "氦气海关进口数据_图片说明.md"

    customs.to_csv(output_csv, index=False, encoding="utf-8-sig")
    write_json(customs, output_json)

    image_data = customs[
        (customs["阈值"] == "重量>1000KG")
        & (customs["进出口"] == "进口")
        & (customs["年份"].between(2015, 2023))
        & (customs["时期"] == "全年")
    ][["年份", "重量_kg", "人民币", "体积_m3", "美元", "人民币_元每m3", "人民币_元每kg"]]

    image_data.to_csv(image_csv, index=False, encoding="utf-8-sig")
    write_json(image_data, image_json)

    summary = customs.groupby(["阈值", "进出口"], dropna=False).agg(
        记录数=("年份标签", "count"),
        起始年份=("年份", "min"),
        结束年份=("年份", "max"),
        总重量_kg=("重量_kg", "sum"),
        总体积_m3=("体积_m3", "sum"),
        总人民币=("人民币", "sum"),
        总美元=("美元", "sum"),
    ).reset_index()

    note = [
        "# 氦气海关进口数据图片说明",
        "",
        "- 原图导出：`outputs/converted_data/images/氦气海关进口数据.png`",
        "- 清洗长表：`outputs/processed_data/氦气海关进出口数据_清洗长表.csv`",
        "- 图片对应数据 CSV：`outputs/converted_data/image_extracts/氦气海关进口数据_图片对应数据.csv`",
        "- 图片对应数据 JSON：`outputs/converted_data/image_extracts/氦气海关进口数据_图片对应数据.json`",
        "",
        "## 图片含义",
        "",
        "该图片展示 2015-2023 年氦气进口重量与人民币金额的变化。蓝色柱状图对应重量，绿色折线对应人民币金额。",
        "",
        "根据同一工作表中的原始表格判断，图片对应的数据口径应为：`重量>1000KG`、`进口`、`2015-2023 全年`。",
        "",
        "## 数据口径汇总",
        "",
        write_markdown_table(summary),
        "",
        "## 图片对应数据预览",
        "",
        write_markdown_table(image_data),
        "",
        "## 建模注意事项",
        "",
        "- 该 sheet 同时包含 `重量>1000KG` 和 `重量>2000KG` 两套口径，且同时包含进口与出口，应在建模前明确使用哪个口径。",
        "- 图片只画了进口重量和人民币金额，没有画体积、美元金额和出口数据。",
        "- 2024 年只有 `1-3月` 数据，不能直接与 2015-2023 全年数据同比比较；若用于预测或趋势分析，应单独标记为季度数据。",
        "- 后续价格分析可优先使用 `人民币_元每m3` 或 `人民币_元每kg` 作为单位价格指标。",
    ]
    note_path.write_text("\n".join(note), encoding="utf-8")

    print(f"已生成清洗长表: {output_csv}")
    print(f"已生成图片对应数据: {image_csv}")
    print(f"已生成图片说明: {note_path}")


if __name__ == "__main__":
    main()
