from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTED_DIR = PROJECT_ROOT / "outputs" / "converted_data" / "csv"
PROCESSED_DIR = PROJECT_ROOT / "outputs" / "processed_data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "problem1"
TARGET_YEAR = 2027

USD_CNY = 7.10
IMPORT_TARIFF_RATE = 0.15
MIN_PROFIT_RATE = 0.08
LIQUID_HELIUM_BASE_TRANSPORT_YUAN_PER_M3 = 6.0


@dataclass
class ForecastResult:
    value: float
    slope: float
    intercept: float
    source: str


def linear_forecast(df: pd.DataFrame, year_col: str, value_col: str, target_year: int) -> ForecastResult:
    clean = df[[year_col, value_col]].dropna()
    x = clean[year_col].astype(float).to_numpy()
    y = clean[value_col].astype(float).to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    value = float(slope * target_year + intercept)
    return ForecastResult(value=value, slope=float(slope), intercept=float(intercept), source=value_col)


def classify_process(process: Any) -> tuple[str, float]:
    text = "" if pd.isna(process) else str(process)
    if any(keyword in text for keyword in ["深冷", "低温", "精馏"]):
        return "深冷法", 8.0
    if any(keyword in text for keyword in ["PAS", "PSA", "变压吸附", "吸附", "BOG"]):
        return "PAS/吸附法", 10.0
    if "膜" in text:
        return "膜分离法", 12.0
    return "未注明工艺", 10.0


def status_factor(status: Any) -> float:
    if status == "在产":
        return 1.0
    if status == "建设中":
        return 1.0
    if status == "计划中":
        return 0.5
    return 0.0


def build_demand_forecast() -> tuple[ForecastResult, pd.DataFrame]:
    consumption = pd.read_csv(CONVERTED_DIR / "氦气消费量.csv")
    consumption = consumption.rename(columns={"中国消费量(万方)（来源共研网）": "中国需求量_万方"})
    base = consumption[consumption["年份"].between(2018, 2022)][["年份", "中国需求量_万方"]].copy()

    # 2023 年消费量在附件中缺失。为避免单点突变，使用 2022 与题目背景 2024 年需求量之间的线性插值。
    base = pd.concat(
        [
            base,
            pd.DataFrame(
                [
                    {"年份": 2023, "中国需求量_万方": (2186.6 + 2577.0) / 2},
                    {"年份": 2024, "中国需求量_万方": 2577.0},
                ]
            ),
        ],
        ignore_index=True,
    )
    forecast = linear_forecast(base, "年份", "中国需求量_万方", TARGET_YEAR)
    forecast.value = max(forecast.value, 0.0)
    return forecast, base


def build_domestic_supply_forecast() -> tuple[ForecastResult, pd.DataFrame, pd.DataFrame]:
    production = pd.read_csv(CONVERTED_DIR / "氦气产量.csv")
    production = production[["年份", "中国产量(万方)"]].dropna()
    production = production[production["年份"].between(2019, 2021)]
    background = pd.DataFrame(
        [
            {"年份": 2023, "中国产量(万方)": 350.0},
            {"年份": 2024, "中国产量(万方)": 434.0},
        ]
    )
    base = pd.concat([production, background], ignore_index=True)
    forecast = linear_forecast(base, "年份", "中国产量(万方)", TARGET_YEAR)
    forecast.value = max(forecast.value, 0.0)

    plants = pd.read_csv(CONVERTED_DIR / "生产模式和生产最大能力.csv")
    plants[["工艺分类", "单位运营成本_元每m3"]] = plants["提氦工艺"].apply(
        lambda value: pd.Series(classify_process(value))
    )
    plants["2027可用系数"] = plants["氦气厂生产状态"].apply(status_factor)
    plants["2027名义可用产能_万方"] = plants["氦气产能(万方/年)"].fillna(0) * plants["2027可用系数"]

    capacity_by_process = (
        plants.groupby(["工艺分类", "单位运营成本_元每m3"], dropna=False)["2027名义可用产能_万方"]
        .sum()
        .reset_index()
        .sort_values("单位运营成本_元每m3")
    )
    total_capacity = capacity_by_process["2027名义可用产能_万方"].sum()
    forecast.value = min(forecast.value, total_capacity)
    return forecast, base, capacity_by_process


def build_import_price_forecast() -> tuple[ForecastResult, pd.DataFrame]:
    price = pd.read_csv(CONVERTED_DIR / "氦气进口价格.csv", header=1)
    price = price.rename(columns={"年份": "年份", "氦气价格（元/立方）": "进口单价_元每m3"})
    price = price[price["年份"].between(2018, 2023)][["年份", "进口单价_元每m3"]]
    forecast = linear_forecast(price, "年份", "进口单价_元每m3", TARGET_YEAR)
    forecast.value = max(forecast.value, 0.0)
    return forecast, price


def build_route_options(import_price_yuan_per_m3: float) -> pd.DataFrame:
    routes = pd.read_csv(CONVERTED_DIR / "运输路线.csv")
    mean_freight = routes["运费总价(美元)"].mean()
    country_price_factor = {
        "卡塔尔": 0.96,
        "澳大利亚": 1.00,
        "阿尔及利亚": 1.03,
        "美国": 1.08,
    }
    country_capacity_share = {
        "卡塔尔": 0.54,
        "澳大利亚": 0.08,
        "阿尔及利亚": 0.12,
        "美国": 0.26,
    }

    route_counts = routes.groupby("起始国家")["序号"].transform("count")
    routes["采购单价_元每m3"] = routes["起始国家"].map(country_price_factor).fillna(1.0) * import_price_yuan_per_m3
    routes["关税后采购单价_元每m3"] = routes["采购单价_元每m3"] * (1 + IMPORT_TARIFF_RATE)
    routes["路线运输成本_元每m3"] = (
        LIQUID_HELIUM_BASE_TRANSPORT_YUAN_PER_M3 * routes["运费总价(美元)"] / mean_freight
    )
    routes["总进口成本_元每m3"] = routes["关税后采购单价_元每m3"] + routes["路线运输成本_元每m3"]
    routes["国家容量份额"] = routes["起始国家"].map(country_capacity_share).fillna(0.0)
    routes["路线容量份额"] = routes["国家容量份额"] / route_counts
    return routes.sort_values("总进口成本_元每m3").reset_index(drop=True)


def allocate_by_cost(options: pd.DataFrame, demand_wanfang: float) -> pd.DataFrame:
    remaining = demand_wanfang
    rows: list[dict[str, Any]] = []
    for _, option in options.sort_values("单位成本_元每m3").iterrows():
        quantity = min(remaining, option["最大供应量_万方"])
        if quantity <= 1e-9:
            continue
        rows.append({**option.to_dict(), "供应量_万方": quantity})
        remaining -= quantity
        if remaining <= 1e-9:
            break

    result = pd.DataFrame(rows)
    if remaining > 1e-6:
        raise ValueError(f"供应能力不足，仍缺口 {remaining:.2f} 万方")
    return result


def dataframe_to_markdown(df: pd.DataFrame, float_digits: int = 2) -> str:
    if df.empty:
        return "空表"
    table = df.copy()
    for col in table.columns:
        if pd.api.types.is_float_dtype(table[col]):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{x:.{float_digits}f}")
    columns = [str(col) for col in table.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in table.itertuples(index=False, name=None):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def save_problem_figures(
    demand_base: pd.DataFrame,
    domestic_base: pd.DataFrame,
    import_price_base: pd.DataFrame,
    allocation: pd.DataFrame,
    routes: pd.DataFrame,
    demand_forecast: ForecastResult,
    domestic_forecast: ForecastResult,
    import_price_forecast: ForecastResult,
) -> dict[str, Path]:
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    figures: dict[str, Path] = {}

    forecast_path = OUTPUT_DIR / "problem1_forecasts.png"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    forecast_specs = [
        (axes[0], demand_base, "年份", "中国需求量_万方", demand_forecast, "中国需求量预测", "万m3"),
        (axes[1], domestic_base, "年份", "中国产量(万方)", domestic_forecast, "国内可供量预测", "万m3"),
        (axes[2], import_price_base, "年份", "进口单价_元每m3", import_price_forecast, "进口采购价预测", "元/m3"),
    ]
    for ax, df, x_col, y_col, forecast, title, ylabel in forecast_specs:
        x = df[x_col].astype(float).to_numpy()
        y = df[y_col].astype(float).to_numpy()
        line_x = np.array([x.min(), TARGET_YEAR])
        line_y = forecast.slope * line_x + forecast.intercept
        ax.scatter(x, y, color="#4E79A7", label="历史/校准数据", zorder=3)
        ax.plot(line_x, line_y, color="#F28E2B", label="线性趋势")
        ax.scatter([TARGET_YEAR], [forecast.value], color="#E15759", label="2027预测", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("年份")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(forecast_path, dpi=180)
    plt.close(fig)
    figures["预测过程图"] = forecast_path

    mix_path = OUTPUT_DIR / "problem1_supply_mix.png"
    fig, ax = plt.subplots(figsize=(10, 5.6))
    plot_data = allocation.copy()
    colors = plot_data["类型"].map({"国内运营": "#59A14F", "进口采购运输": "#4E79A7"})
    ax.bar(plot_data["方案"], plot_data["供应量_万方"], color=colors)
    ax.set_ylabel("供应量（万m3）")
    ax.set_title("2027年利润最大化供应组合")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(mix_path, dpi=180)
    plt.close(fig)
    figures["供应组合图"] = mix_path

    cost_path = OUTPUT_DIR / "problem1_unit_cost_ranking.png"
    cost_data = allocation.sort_values("单位成本_元每m3")
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(cost_data["方案"], cost_data["单位成本_元每m3"], color="#76B7B2")
    ax.set_xlabel("单位成本（元/m3）")
    ax.set_title("供应方案单位成本排序")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(cost_path, dpi=180)
    plt.close(fig)
    figures["单位成本排序图"] = cost_path

    profit_path = OUTPUT_DIR / "problem1_profit_structure.png"
    profit_data = allocation[["方案", "销售收入_万元", "总成本_万元", "利润_万元"]].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    x = np.arange(len(profit_data))
    width = 0.28
    ax.bar(x - width, profit_data["销售收入_万元"], width, label="销售收入", color="#4E79A7")
    ax.bar(x, profit_data["总成本_万元"], width, label="总成本", color="#F28E2B")
    ax.bar(x + width, profit_data["利润_万元"], width, label="利润", color="#59A14F")
    ax.set_xticks(x)
    ax.set_xticklabels(profit_data["方案"], rotation=35, ha="right")
    ax.set_ylabel("金额（万元）")
    ax.set_title("各方案收入、成本与利润")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(profit_path, dpi=180)
    plt.close(fig)
    figures["利润结构图"] = profit_path

    route_path = OUTPUT_DIR / "problem1_route_cost_stack.png"
    route_data = routes.copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    labels = route_data["起始国家"] + "\n" + route_data["起始港"] + "->" + route_data["目的港"]
    ax.bar(labels, route_data["关税后采购单价_元每m3"], label="关税后采购单价", color="#4E79A7")
    ax.bar(
        labels,
        route_data["路线运输成本_元每m3"],
        bottom=route_data["关税后采购单价_元每m3"],
        label="运输成本",
        color="#F28E2B",
    )
    ax.set_ylabel("综合进口成本（元/m3）")
    ax.set_title("进口路线成本分解")
    ax.tick_params(axis="x", labelsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(route_path, dpi=180)
    plt.close(fig)
    figures["进口路线成本分解图"] = route_path

    return figures


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    demand_forecast, demand_base = build_demand_forecast()
    domestic_forecast, domestic_base, capacity_by_process = build_domestic_supply_forecast()
    import_price_forecast, import_price_base = build_import_price_forecast()
    routes = build_route_options(import_price_forecast.value)

    market_price_2023 = 241.0
    import_price_2023 = float(import_price_base.loc[import_price_base["年份"] == 2023, "进口单价_元每m3"].iloc[0])
    sale_price_2027 = market_price_2023 * import_price_forecast.value / import_price_2023

    domestic_options = capacity_by_process.rename(
        columns={
            "工艺分类": "方案",
            "2027名义可用产能_万方": "最大供应量_万方",
            "单位运营成本_元每m3": "单位成本_元每m3",
        }
    )
    domestic_options["类型"] = "国内运营"
    domestic_options["路线"] = "国内提氦"

    domestic_cap = min(domestic_forecast.value, demand_forecast.value)
    import_need = max(demand_forecast.value - domestic_cap, 0.0)
    route_options = routes.copy()
    route_options["类型"] = "进口采购运输"
    route_options["方案"] = route_options["起始国家"] + "：" + route_options["起始港"] + "->" + route_options["目的港"]
    route_options["路线"] = route_options["起始港"] + "->" + route_options["目的港"]
    route_options["单位成本_元每m3"] = route_options["总进口成本_元每m3"]
    route_options["最大供应量_万方"] = route_options["路线容量份额"] * import_need

    domestic_allocation = allocate_by_cost(
        domestic_options[["类型", "方案", "路线", "单位成本_元每m3", "最大供应量_万方"]],
        domestic_cap,
    )
    import_allocation = allocate_by_cost(
        route_options[["类型", "方案", "路线", "单位成本_元每m3", "最大供应量_万方"]],
        import_need,
    )
    allocation = pd.concat([domestic_allocation, import_allocation], ignore_index=True)
    allocation["销售收入_万元"] = allocation["供应量_万方"] * 10000 * sale_price_2027 / 10000
    allocation["总成本_万元"] = allocation["供应量_万方"] * 10000 * allocation["单位成本_元每m3"] / 10000
    allocation["利润_万元"] = allocation["销售收入_万元"] - allocation["总成本_万元"]
    allocation["利润率"] = allocation["利润_万元"] / allocation["销售收入_万元"]

    summary = pd.DataFrame(
        [
            {"指标": "2027预测需求", "数值": demand_forecast.value, "单位": "万m3"},
            {"指标": "2027国内可运营供应量", "数值": domestic_cap, "单位": "万m3"},
            {"指标": "2027进口需求量", "数值": import_need, "单位": "万m3"},
            {"指标": "2027预测进口采购基准价", "数值": import_price_forecast.value, "单位": "元/m3"},
            {"指标": "2027预测销售价格", "数值": sale_price_2027, "单位": "元/m3"},
            {"指标": "方案总收入", "数值": allocation["销售收入_万元"].sum(), "单位": "万元"},
            {"指标": "方案总成本", "数值": allocation["总成本_万元"].sum(), "单位": "万元"},
            {"指标": "方案最大利润", "数值": allocation["利润_万元"].sum(), "单位": "万元"},
            {"指标": "综合利润率", "数值": allocation["利润_万元"].sum() / allocation["销售收入_万元"].sum(), "单位": ""},
        ]
    )

    allocation_path = OUTPUT_DIR / "problem1_2027_optimal_plan.csv"
    summary_path = OUTPUT_DIR / "problem1_summary.csv"
    routes_path = OUTPUT_DIR / "problem1_route_costs.csv"
    report_path = OUTPUT_DIR / "problem1_report.md"
    figure_path = OUTPUT_DIR / "problem1_supply_mix.png"

    allocation.to_csv(allocation_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    routes.to_csv(routes_path, index=False, encoding="utf-8-sig")

    figures = save_problem_figures(
        demand_base=demand_base,
        domestic_base=domestic_base,
        import_price_base=import_price_base,
        allocation=allocation,
        routes=routes,
        demand_forecast=demand_forecast,
        domestic_forecast=domestic_forecast,
        import_price_forecast=import_price_forecast,
    )

    report = [
        "# 问题1：2027年氦气供应链利润最大化模型",
        "",
        "## 数学符号",
        "",
        "| 符号 | 含义 | 单位 |",
        "| --- | --- | --- |",
        "| $i \\in I$ | 供应方案，包括国内运营工艺和进口运输路线 | - |",
        "| $x_i$ | 第 $i$ 个方案的供应量 | 万m3 |",
        "| $D_{2027}$ | 2027 年中国氦气需求量 | 万m3 |",
        "| $U_i$ | 第 $i$ 个方案的最大可供应量 | 万m3 |",
        "| $p$ | 2027 年销售价格 | 元/m3 |",
        "| $c_i$ | 第 $i$ 个方案单位供应成本 | 元/m3 |",
        "| $q_r$ | 第 $r$ 条进口路线采购量 | 万m3 |",
        "| $t$ | 进口关税率 | - |",
        "| $f_r$ | 第 $r$ 条路线单位运输成本 | 元/m3 |",
        "",
        "## 需求、供给和价格预测公式",
        "",
        "对需求、国内实际可供量和进口采购基准价均采用一元线性趋势模型：",
        "",
        "$$",
        "y_t = a + bt + \\varepsilon_t",
        "$$",
        "",
        "其中 $t$ 为年份，$y_t$ 分别表示需求量、国内产量或进口采购价格。参数由最小二乘法估计：",
        "",
        "$$",
        "b = \\frac{\\sum_{t=1}^{n}(t-\\bar{t})(y_t-\\bar{y})}{\\sum_{t=1}^{n}(t-\\bar{t})^2}, \\qquad",
        "a = \\bar{y} - b\\bar{t}",
        "$$",
        "",
        "因此 2027 年预测值为：",
        "",
        "$$",
        "\\hat{y}_{2027}=\\hat{a}+\\hat{b}\\times 2027",
        "$$",
        "",
        "销售价格按 2023 年市场价格与进口采购价的比例外推：",
        "",
        "$$",
        "p_{2027}=p_{2023}^{market}\\cdot\\frac{\\hat{c}_{2027}^{import}}{c_{2023}^{import}}",
        "$$",
        "",
        "进口路线的综合单位成本为：",
        "",
        "$$",
        "c_r^{import}=c_r^{purchase}(1+t)+f_r",
        "$$",
        "",
        "运输成本按附件路线运费相对均值修正：",
        "",
        "$$",
        "f_r=6\\cdot\\frac{F_r}{\\bar{F}}",
        "$$",
        "",
        "## 模型设定",
        "",
        "目标函数为利润最大化。在满足 2027 年需求量的前提下，销售价格对所有供应来源相同，因此模型等价于在供应能力约束下最小化单位供应成本。",
        "",
        "设供应方案集合为 $I$，决策变量 $x_i$ 为第 $i$ 类方案供应量（万m3），目标函数为：",
        "",
        "$$",
        "\\max Z = \\sum_{i\\in I}(p-c_i)x_i\\times 10^4",
        "$$",
        "",
        "约束条件：",
        "",
        "$$",
        "\\sum_{i\\in I}x_i = D_{2027}",
        "$$",
        "",
        "$$",
        "0\\le x_i\\le U_i,\\quad i\\in I",
        "$$",
        "",
        "$$",
        "x_i \\ge 0,\\quad i\\in I",
        "$$",
        "",
        "由于各方案单位成本为常数，且销售价格相同，该线性规划的最优解等价于按 $c_i$ 从低到高依次启用供应方案，直到满足需求。",
        "",
        "## 核心假设",
        "",
        "- 问题1仅从经济效益出发，不引入地缘政治断供风险；供应稳定性在问题2处理。",
        "- 2027 年中国需求量用 2018-2024 年消费数据线性预测，其中 2023 年由 2022 与 2024 年插值得到，2024 年需求采用题目背景 2577 万m3。",
        "- 国内可运营量用中国实际产量趋势预测，并受项目产能表约束；在产和建设中项目视为 2027 年可用，计划中项目按 50% 可用计。",
        "- 国内提氦成本采用附件测试数据：深冷法 8 元/m3，PAS/吸附法 10 元/m3，膜分离法 12 元/m3。",
        "- 进口采购基准价用 2018-2023 年海关进口单价线性预测；进口关税按 15% 计。",
        "- 运输成本以液氦运输 6 元/m3 为基准，并按运输路线表中的运费总价相对均值做路线差异修正。",
        "- 销售价格以 2023 年管束氦市场均价 241 元/m3 为基准，随进口采购基准价同比例调整至 2027 年。",
        "",
        "## 预测与汇总",
        "",
        dataframe_to_markdown(summary),
        "",
        "## 可视化结果",
        "",
        f"![预测过程]({figures['预测过程图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![供应组合]({figures['供应组合图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![单位成本排序]({figures['单位成本排序图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![利润结构]({figures['利润结构图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![进口路线成本分解]({figures['进口路线成本分解图'].relative_to(PROJECT_ROOT)})",
        "",
        "## 最优采购、运输及运营方案",
        "",
        dataframe_to_markdown(
            allocation[
                [
                    "类型",
                    "方案",
                    "供应量_万方",
                    "单位成本_元每m3",
                    "销售收入_万元",
                    "总成本_万元",
                    "利润_万元",
                    "利润率",
                ]
            ],
            float_digits=4,
        ),
        "",
        "## 进口路线成本排序",
        "",
        dataframe_to_markdown(
            routes[
                [
                    "起始国家",
                    "起始港",
                    "目的港",
                    "采购单价_元每m3",
                    "关税后采购单价_元每m3",
                    "路线运输成本_元每m3",
                    "总进口成本_元每m3",
                ]
            ],
            float_digits=4,
        ),
        "",
        "## 结论",
        "",
        "在当前确定性经济模型下，国内提氦运营成本显著低于进口采购成本，因此最优策略是优先释放国内可运营产量；剩余缺口再按综合单位成本从低到高选择进口路线。进口路线中卡塔尔路线具有明显成本优势，应作为主要进口来源，其余进口量由澳大利亚、阿尔及利亚和美国路线补足。",
        "",
        "需要注意，问题1没有考虑供应中断、出口管制和过度集中风险；若加入这些因素，最优解会向多元化和冗余储备方向移动。",
    ]
    report_path.write_text("\n".join(report), encoding="utf-8")

    print(f"已生成问题1报告: {report_path}")
    print(f"已生成最优方案: {allocation_path}")
    print(f"已生成汇总: {summary_path}")
    print(f"已生成图表: {figure_path}")


if __name__ == "__main__":
    main()
