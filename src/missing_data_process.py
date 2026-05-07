from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_DIR = PROJECT_ROOT / "outputs" / "converted_data" / "csv"
PROCESSED_DIR = PROJECT_ROOT / "outputs" / "processed_data"
CUSTOMS_CLEAN_FILE = PROCESSED_DIR / "氦气海关进出口数据_清洗长表.csv"

DIAGNOSIS_FILE = PROCESSED_DIR / "missing_diagnosis.csv"
KEY_SERIES_FILE = PROCESSED_DIR / "key_series_missing_filled.csv"
REPORT_FILE = PROCESSED_DIR / "missing_data_process_report.md"


def read_csv_safely(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def normalize_value(value: Any, digits: int = 4) -> Any:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return round(value, digits)
    return value


def numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def is_year_like(column: str) -> bool:
    return column in {"年份", "年", "年分", "年份.1"} or "年份" in column or column in {"Date", "日期", " 日期"}


def parse_years(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.year

    text_years = series.astype(str).str.extract(r"(\d{4})", expand=False)
    years = pd.to_numeric(text_years, errors="coerce")
    valid_years = years[years.between(1800, 2100)]
    if len(valid_years) >= max(3, int(series.notna().sum() * 0.5)):
        return years.where(years.between(1800, 2100))

    parsed_dates = pd.to_datetime(series, errors="coerce")
    return parsed_dates.dt.year


def recommend_action(file_name: str, column: str, series: pd.Series) -> str:
    missing_rate = float(series.isna().mean()) if len(series) else 0.0
    numeric = numeric_series(series)
    zero_count = int((numeric == 0).sum())
    non_null = int(series.notna().sum())

    if non_null == 0 or column.startswith("Unnamed"):
        return "结构空列或分隔列，不作为建模变量。"
    if "小计" in "".join(series.dropna().astype(str).head(5).tolist()):
        return "疑似费用层级或汇总行，优先按项目结构核算，不直接均值填补。"
    if "产量" in column and zero_count > 0:
        return "0 多数表示未投产或无产量，保留；孤立缺失值再按邻近年份或外部背景补齐。"
    if "价格" in column and zero_count > 0:
        return "价格类指标不应为 0，应核查并转为缺失后处理。"
    if missing_rate >= 0.4:
        return "缺失率较高，原则上不作为核心解释变量；必要时回源核查或做情景分析。"
    if missing_rate > 0:
        return "低到中等缺失，按变量含义采用插值、分组中位数或趋势外推。"
    return "无明显缺失，保留原值。"


def build_missing_diagnosis() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    files = sorted(CONVERTED_DIR.glob("*.csv"))
    if CUSTOMS_CLEAN_FILE.exists():
        files.append(CUSTOMS_CLEAN_FILE)

    for path in files:
        df = read_csv_safely(path)
        if df.empty and len(df.columns) == 0:
            rows.append(
                {
                    "文件": str(path.relative_to(PROJECT_ROOT)),
                    "字段": "",
                    "行数": 0,
                    "缺失数": 0,
                    "缺失率": 1.0,
                    "0值数": 0,
                    "0值率": 0.0,
                    "年份范围": "",
                    "缺失年份_至2025": "",
                    "处理建议": "空表或图片表，不能直接建模；优先使用图片摘录或其他结构化表。",
                }
            )
            continue

        year_ranges: dict[str, tuple[int, int, str]] = {}
        for column in df.columns:
            if not is_year_like(str(column)):
                continue
            years = parse_years(df[column]).dropna().astype(int)
            if years.empty:
                continue
            start, end = int(years.min()), int(years.max())
            full = set(range(start, min(2025, max(end, 2025)) + 1))
            missing = sorted(full - set(years.tolist()))
            year_ranges[str(column)] = (start, end, ",".join(map(str, missing)))

        for column in df.columns:
            series = df[column]
            numeric = numeric_series(series)
            zero_count = int((numeric == 0).sum())
            year_info = year_ranges.get(str(column), None)
            rows.append(
                {
                    "文件": str(path.relative_to(PROJECT_ROOT)),
                    "字段": str(column),
                    "行数": len(df),
                    "缺失数": int(series.isna().sum()),
                    "缺失率": float(series.isna().mean()) if len(df) else 0.0,
                    "0值数": zero_count,
                    "0值率": zero_count / len(df) if len(df) else 0.0,
                    "年份范围": f"{year_info[0]}-{year_info[1]}" if year_info else "",
                    "缺失年份_至2025": year_info[2] if year_info else "",
                    "处理建议": recommend_action(path.name, str(column), series),
                }
            )
    return pd.DataFrame(rows)


def linear_estimate(history: pd.DataFrame, value_col: str, target_year: int, recent_start: int | None = None) -> float:
    data = history[["年份", value_col]].dropna().copy()
    if recent_start is not None:
        data = data[data["年份"] >= recent_start]
    if len(data) < 2:
        return float(history[value_col].dropna().iloc[-1])
    x = data["年份"].astype(float).to_numpy()
    y = data[value_col].astype(float).to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    return max(float(slope * target_year + intercept), 0.0)


def add_series_rows(
    rows: list[dict[str, Any]],
    metric: str,
    df: pd.DataFrame,
    value_col: str,
    source: str,
    note: str,
) -> None:
    for _, row in df.iterrows():
        rows.append(
            {
                "指标": metric,
                "年份": int(row["年份"]),
                "原始值": normalize_value(row.get("原始值", row[value_col])),
                "处理值": normalize_value(row[value_col]),
                "数据状态": row.get("数据状态", "原始"),
                "处理方法": row.get("处理方法", "保留原始数据"),
                "来源": source,
                "说明": row.get("说明", note),
            }
        )


def build_key_series() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    demand = pd.read_csv(CONVERTED_DIR / "氦气消费量.csv").rename(
        columns={"中国消费量(万方)（来源共研网）": "中国需求量_万方"}
    )
    demand["原始值"] = demand["中国需求量_万方"]
    demand["数据状态"] = "原始"
    demand["处理方法"] = "保留原始数据"
    demand["说明"] = "2015-2022 年附件原始消费量。"
    demand_bg = pd.DataFrame(
        [
            {
                "年份": 2023,
                "中国需求量_万方": (2186.6 + 2577.0) / 2,
                "原始值": "",
                "数据状态": "估计",
                "处理方法": "2022 与题目背景 2024 需求量线性插值",
                "说明": "用于连接 2022 原始值与 2024 背景值。",
            },
            {
                "年份": 2024,
                "中国需求量_万方": 2577.0,
                "原始值": "",
                "数据状态": "背景给定",
                "处理方法": "采用题目背景或前序建模口径",
                "说明": "不是附件表内历史观测值。",
            },
        ]
    )
    demand_all = pd.concat([demand, demand_bg], ignore_index=True)
    demand_2025 = linear_estimate(demand_all, "中国需求量_万方", 2025, recent_start=2019)
    demand_all = pd.concat(
        [
            demand_all,
            pd.DataFrame(
                [
                    {
                        "年份": 2025,
                        "中国需求量_万方": demand_2025,
                        "原始值": "",
                        "数据状态": "预测",
                        "处理方法": "2019-2024 线性趋势外推",
                        "说明": "外推值只用于建模基准，需做敏感性分析。",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    add_series_rows(rows, "中国需求量_万方", demand_all, "中国需求量_万方", "outputs/converted_data/csv/氦气消费量.csv", "")

    production = pd.read_csv(CONVERTED_DIR / "氦气产量.csv")[["年份", "中国产量(万方)"]].copy()
    production["原始值"] = production["中国产量(万方)"]
    production["数据状态"] = "原始"
    production["处理方法"] = "保留原始数据"
    production["说明"] = "早年 0 值表示未形成规模产量，保留为真实 0。"
    production.loc[production["年份"] == 2022, "中国产量(万方)"] = production.loc[
        production["年份"].between(2020, 2021), "中国产量(万方)"
    ].mean()
    production.loc[production["年份"] == 2022, "数据状态"] = "填补"
    production.loc[production["年份"] == 2022, "处理方法"] = "邻近两年均值填补"
    production.loc[production["年份"] == 2022, "说明"] = "附件中 2022 年中国产量为空，采用 2020-2021 稳定值填补。"
    production_bg = pd.DataFrame(
        [
            {
                "年份": 2023,
                "中国产量(万方)": 350.0,
                "原始值": "",
                "数据状态": "背景给定",
                "处理方法": "采用题目背景或前序建模口径",
                "说明": "不是附件表内历史观测值。",
            },
            {
                "年份": 2024,
                "中国产量(万方)": 434.0,
                "原始值": "",
                "数据状态": "背景给定",
                "处理方法": "采用题目背景或前序建模口径",
                "说明": "不是附件表内历史观测值。",
            },
        ]
    )
    production_all = pd.concat([production, production_bg], ignore_index=True)
    prod_2025 = linear_estimate(production_all[production_all["年份"] >= 2019], "中国产量(万方)", 2025)
    production_all = pd.concat(
        [
            production_all,
            pd.DataFrame(
                [
                    {
                        "年份": 2025,
                        "中国产量(万方)": prod_2025,
                        "原始值": "",
                        "数据状态": "预测",
                        "处理方法": "2019-2024 线性趋势外推",
                        "说明": "国内产量增长快，外推不确定性较高，建议做保守/基准/乐观情景。",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    add_series_rows(rows, "中国产量_万方", production_all, "中国产量(万方)", "outputs/converted_data/csv/氦气产量.csv", "")

    price = pd.read_csv(CONVERTED_DIR / "氦气进口价格.csv", header=1).rename(
        columns={"氦气价格（元/立方）": "进口价格_元每m3"}
    )
    price = price[["年份", "进口价格_元每m3"]].copy()
    price["原始值"] = price["进口价格_元每m3"]
    price["数据状态"] = "原始"
    price["处理方法"] = "保留原始数据"
    price["说明"] = "2015-2023 年附件原始进口单价。"
    for year in [2024, 2025]:
        value = linear_estimate(price, "进口价格_元每m3", year, recent_start=2019)
        price = pd.concat(
            [
                price,
                pd.DataFrame(
                    [
                        {
                            "年份": year,
                            "进口价格_元每m3": value,
                            "原始值": "",
                            "数据状态": "预测",
                            "处理方法": "2019-2023 线性趋势外推",
                            "说明": "价格外推受市场波动影响大，建议在模型中设上下浮动情景。",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    add_series_rows(rows, "进口价格_元每m3", price, "进口价格_元每m3", "outputs/converted_data/csv/氦气进口价格.csv", "")

    if CUSTOMS_CLEAN_FILE.exists():
        customs = pd.read_csv(CUSTOMS_CLEAN_FILE)
        customs_full = customs[
            (customs["阈值"] == "重量>1000KG") & (customs["进出口"] == "进口") & (customs["时期"] == "全年")
        ][["年份", "体积_m3", "人民币_元每m3"]].copy()
        customs_full = customs_full.rename(columns={"体积_m3": "海关进口体积_m3", "人民币_元每m3": "海关进口单价_元每m3"})
        for col in ["海关进口体积_m3", "海关进口单价_元每m3"]:
            tmp = customs_full[["年份", col]].dropna().copy()
            tmp["原始值"] = tmp[col]
            tmp["数据状态"] = "原始"
            tmp["处理方法"] = "保留全年口径原始数据"
            tmp["说明"] = "仅使用全年数据；2024 年 1-3 月不并入全年序列。"
            for year in [2024, 2025]:
                tmp = pd.concat(
                    [
                        tmp,
                        pd.DataFrame(
                            [
                                {
                                    "年份": year,
                                    col: linear_estimate(tmp, col, year, recent_start=2019),
                                    "原始值": "",
                                    "数据状态": "预测",
                                    "处理方法": "2019-2023 全年口径线性趋势外推",
                                    "说明": "海关 2024 只有 1-3 月，未作为全年观测值。",
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                )
            add_series_rows(rows, col, tmp, col, str(CUSTOMS_CLEAN_FILE.relative_to(PROJECT_ROOT)), "")

    result = pd.DataFrame(rows)
    return result.sort_values(["指标", "年份"]).reset_index(drop=True)


def dataframe_to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    if df.empty:
        return "空表"
    table = df.copy()
    for column in table.columns:
        if pd.api.types.is_float_dtype(table[column]):
            table[column] = table[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    columns = [str(column) for column in table.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(diagnosis: pd.DataFrame, key_series: pd.DataFrame) -> None:
    high_missing = diagnosis[diagnosis["缺失率"] >= 0.4][["文件", "字段", "缺失率", "处理建议"]].head(20)
    zero_focus = diagnosis[diagnosis["0值数"] > 0][["文件", "字段", "0值数", "0值率", "处理建议"]].head(20)
    year_focus = diagnosis[diagnosis["缺失年份_至2025"] != ""][["文件", "字段", "年份范围", "缺失年份_至2025"]].drop_duplicates().head(20)
    key_tail = key_series[key_series["年份"].between(2022, 2025)].copy()

    report = [
        "# 缺失值、0 值与年份不足处理过程",
        "",
        "## 1. 诊断原则",
        "",
        "本项目不统一把 `null` 或 `0` 简单替换为均值。处理前先判断缺失类型：结构性空列、真实 0、附件缺失、年份尾端不足、非全年口径数据。原始附件不被覆盖，所有处理结果写入 `outputs/processed_data/`。",
        "",
        "## 2. 0 值处理",
        "",
        "- 产量类字段中的 0 多数表示当年未投产或无产量，应保留为真实 0。",
        "- 价格、成本、比例类指标若出现 0，通常不符合业务含义，应先转为缺失并回源核查。",
        "- 费用表中的空白小计行、说明行不做均值填补，避免破坏原有层级结构。",
        "",
        "## 3. 年份不足处理",
        "",
        "- 中间年份缺失：优先线性插值。",
        "- 序列末端缺 2024 或 2025：只能外推，标记为 `预测`，不能当作历史观测。",
        "- 海关 2024 年只有 `1-3月` 数据，不与 2015-2023 全年数据直接同比；若要估计全年，应另做季度放大或趋势外推，并明确不确定性。",
        "",
        "## 4. 本次生成文件",
        "",
        f"- 缺失诊断表：`{DIAGNOSIS_FILE.relative_to(PROJECT_ROOT)}`",
        f"- 关键指标补齐表：`{KEY_SERIES_FILE.relative_to(PROJECT_ROOT)}`",
        f"- 处理说明：`{REPORT_FILE.relative_to(PROJECT_ROOT)}`",
        "",
        "## 5. 高缺失字段示例",
        "",
        dataframe_to_markdown(high_missing, digits=2),
        "",
        "## 6. 含 0 值字段示例",
        "",
        dataframe_to_markdown(zero_focus, digits=2),
        "",
        "## 7. 年份覆盖不足字段示例",
        "",
        dataframe_to_markdown(year_focus, digits=2),
        "",
        "## 8. 关键指标 2022-2025 处理结果",
        "",
        dataframe_to_markdown(key_tail, digits=2),
        "",
        "## 9. 可写入论文的方法表述",
        "",
        "对附件数据首先进行完整性诊断，统计各字段缺失率、0 值比例和年份覆盖范围。对产量类指标，依据行业含义将未投产年份的 0 值保留为真实值；对价格、成本等理论上不应为 0 的指标，将异常 0 视为缺失并进行核查。对于时间序列中间缺失年份，采用线性插值；对于末端缺失年份，采用近年趋势外推并标记为预测值，不作为历史观测。对于 2024 年仅有 1-3 月口径的海关数据，不直接与全年数据比较，而是单独标记或通过趋势模型估计全年值。对外推得到的关键参数，在后续模型中设置保守、基准、乐观情景进行敏感性分析，以评估缺失处理对结论的影响。",
        "",
    ]
    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    diagnosis = build_missing_diagnosis()
    key_series = build_key_series()
    diagnosis.to_csv(DIAGNOSIS_FILE, index=False, encoding="utf-8-sig")
    key_series.to_csv(KEY_SERIES_FILE, index=False, encoding="utf-8-sig")
    write_report(diagnosis, key_series)

    print(f"已生成缺失诊断表: {DIAGNOSIS_FILE}")
    print(f"已生成关键指标补齐表: {KEY_SERIES_FILE}")
    print(f"已生成处理说明: {REPORT_FILE}")


if __name__ == "__main__":
    main()
