from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from problem1_supply_chain import (
    CONVERTED_DIR,
    PROJECT_ROOT,
    TARGET_YEAR,
    allocate_by_cost,
    build_demand_forecast,
    build_domestic_supply_forecast,
    build_import_price_forecast,
    build_route_options,
    dataframe_to_markdown,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "problem2"
PROBLEM1_DIR = PROJECT_ROOT / "outputs" / "problem1"

MAX_SINGLE_SOURCE_SHARE = 0.35
DOMESTIC_FLEX_COST_YUAN_PER_M3 = 260.0
DOMESTIC_FLEX_HOLDING_COST_YUAN_PER_M3 = 18.0
RISK_AVERSION_WEIGHT = 0.75


@dataclass
class BaseContext:
    demand_wanfang: float
    domestic_base_wanfang: float
    domestic_physical_capacity_wanfang: float
    import_need_wanfang: float
    sale_price_yuan_per_m3: float
    import_price_yuan_per_m3: float


def normalize_0_1(series: pd.Series) -> pd.Series:
    min_value = float(series.min())
    max_value = float(series.max())
    if np.isclose(max_value, min_value):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_value) / (max_value - min_value)


def build_base_context() -> tuple[BaseContext, pd.DataFrame, pd.DataFrame]:
    demand_forecast, _ = build_demand_forecast()
    domestic_forecast, _, capacity_by_process = build_domestic_supply_forecast()
    import_price_forecast, import_price_base = build_import_price_forecast()
    routes = build_route_options(import_price_forecast.value)

    market_price_2023 = 241.0
    import_price_2023 = float(import_price_base.loc[import_price_base["年份"] == 2023, "进口单价_元每m3"].iloc[0])
    sale_price_2027 = market_price_2023 * import_price_forecast.value / import_price_2023
    domestic_base = min(domestic_forecast.value, demand_forecast.value)
    cheapest_capacity = float(
        capacity_by_process.sort_values("单位运营成本_元每m3")["2027名义可用产能_万方"].iloc[0]
    )

    context = BaseContext(
        demand_wanfang=demand_forecast.value,
        domestic_base_wanfang=domestic_base,
        domestic_physical_capacity_wanfang=cheapest_capacity,
        import_need_wanfang=max(demand_forecast.value - domestic_base, 0.0),
        sale_price_yuan_per_m3=sale_price_2027,
        import_price_yuan_per_m3=import_price_forecast.value,
    )
    return context, capacity_by_process, routes


def recent_global_gpr() -> tuple[float, pd.DataFrame]:
    gpr = pd.read_csv(CONVERTED_DIR / "GPR_地缘政治风险指数.csv", header=1)
    gpr["Date"] = pd.to_datetime(gpr["Date"], errors="coerce")
    gpr = gpr.dropna(subset=["Date", "GPR"]).copy()
    gpr["GPR"] = pd.to_numeric(gpr["GPR"], errors="coerce")
    gpr = gpr.dropna(subset=["GPR"]).copy()
    gpr["年份"] = gpr["Date"].dt.year
    recent = gpr[gpr["年份"].between(2019, 2023)].copy()
    return float(recent["GPR"].mean()), recent


def build_country_risk_table() -> pd.DataFrame:
    global_gpr, _ = recent_global_gpr()
    global_component = min(max(global_gpr / 200.0, 0.0), 1.0)
    rows = [
        {
            "国家": "卡塔尔",
            "政策管制风险": 0.58,
            "区域冲突风险": 0.62,
            "海运通道风险": 0.42,
            "说明": "中东海湾地区，成本优势明显但集中度高，受区域冲突和出口政策扰动影响较大。",
        },
        {
            "国家": "澳大利亚",
            "政策管制风险": 0.26,
            "区域冲突风险": 0.20,
            "海运通道风险": 0.25,
            "说明": "政治环境相对稳定，供应规模较小，适合作为低风险分散来源。",
        },
        {
            "国家": "阿尔及利亚",
            "政策管制风险": 0.46,
            "区域冲突风险": 0.50,
            "海运通道风险": 0.45,
            "说明": "北非能源出口国，供应稳定性中等，运输距离和区域不确定性较高。",
        },
        {
            "国家": "美国",
            "政策管制风险": 0.54,
            "区域冲突风险": 0.30,
            "海运通道风险": 0.58,
            "说明": "资源和技术能力强，但存在出口管制、长距离运输和双边关系扰动风险。",
        },
    ]
    table = pd.DataFrame(rows)
    table["全球风险背景"] = global_component
    table["综合风险指数"] = (
        0.35 * table["政策管制风险"]
        + 0.25 * table["区域冲突风险"]
        + 0.20 * table["海运通道风险"]
        + 0.20 * table["全球风险背景"]
    )
    table["断供概率"] = 0.04 + 0.16 * table["综合风险指数"]
    table["断供损失率"] = 0.55 + 0.30 * table["综合风险指数"]
    return table


def build_problem2_options(
    context: BaseContext,
    capacity_by_process: pd.DataFrame,
    routes: pd.DataFrame,
    country_risk: pd.DataFrame,
) -> pd.DataFrame:
    domestic_options = capacity_by_process.rename(
        columns={
            "工艺分类": "方案",
            "2027名义可用产能_万方": "最大供应量_万方",
            "单位运营成本_元每m3": "单位成本_元每m3",
        }
    )
    domestic_options["类型"] = "国内运营"
    domestic_options["国家"] = "中国"
    domestic_options["路线"] = "国内提氦"
    domestic_options["综合风险指数"] = 0.08
    domestic_options["断供概率"] = 0.01
    domestic_options["断供损失率"] = 0.20
    domestic_options["风险调整成本_元每m3"] = domestic_options["单位成本_元每m3"]
    domestic_options = domestic_options[["类型", "国家", "方案", "路线", "单位成本_元每m3", "最大供应量_万方", "综合风险指数", "断供概率", "断供损失率", "风险调整成本_元每m3"]]

    domestic_base = allocate_by_cost(domestic_options, context.domestic_base_wanfang)
    domestic_base["最大供应量_万方"] = domestic_base["供应量_万方"]
    domestic_base = domestic_base.drop(columns=["供应量_万方"])
    domestic_spare = max(context.domestic_physical_capacity_wanfang - context.domestic_base_wanfang, 0.0)
    flex_option = pd.DataFrame(
        [
            {
                "类型": "国内弹性保障",
                "国家": "中国",
                "方案": "国内弹性增产/储备轮换",
                "路线": "国内提氦",
                "单位成本_元每m3": DOMESTIC_FLEX_COST_YUAN_PER_M3,
                "最大供应量_万方": domestic_spare,
                "综合风险指数": 0.05,
                "断供概率": 0.005,
                "断供损失率": 0.15,
                "风险调整成本_元每m3": DOMESTIC_FLEX_COST_YUAN_PER_M3
                + DOMESTIC_FLEX_HOLDING_COST_YUAN_PER_M3,
            }
        ]
    )

    route_options = routes.copy()
    route_options["类型"] = "进口采购运输"
    route_options["国家"] = route_options["起始国家"]
    route_options["方案"] = route_options["起始国家"] + "：" + route_options["起始港"] + "->" + route_options["目的港"]
    route_options["路线"] = route_options["起始港"] + "->" + route_options["目的港"]
    route_options["单位成本_元每m3"] = route_options["总进口成本_元每m3"]
    route_options["最大供应量_万方"] = route_options["路线容量份额"] * context.import_need_wanfang
    route_options = route_options.merge(country_risk, left_on="起始国家", right_on="国家", suffixes=("", "_风险"))
    risk_cost = (
        context.sale_price_yuan_per_m3
        * route_options["断供概率"]
        * route_options["断供损失率"]
        * RISK_AVERSION_WEIGHT
    )
    route_options["风险调整成本_元每m3"] = route_options["单位成本_元每m3"] + risk_cost
    route_options = route_options[
        ["类型", "国家", "方案", "路线", "单位成本_元每m3", "最大供应量_万方", "综合风险指数", "断供概率", "断供损失率", "风险调整成本_元每m3"]
    ]

    return pd.concat([domestic_base, flex_option, route_options], ignore_index=True)


def allocate_with_source_cap(options: pd.DataFrame, demand_wanfang: float) -> pd.DataFrame:
    remaining = demand_wanfang
    source_used: dict[str, float] = {}
    rows: list[dict[str, Any]] = []
    cap_wanfang = MAX_SINGLE_SOURCE_SHARE * demand_wanfang

    for _, option in options.sort_values("风险调整成本_元每m3").iterrows():
        country = str(option["国家"])
        max_quantity = float(option["最大供应量_万方"])
        if country != "中国":
            max_quantity = min(max_quantity, cap_wanfang - source_used.get(country, 0.0))
        quantity = min(remaining, max_quantity)
        if quantity <= 1e-9:
            continue
        source_used[country] = source_used.get(country, 0.0) + quantity
        rows.append({**option.to_dict(), "供应量_万方": quantity})
        remaining -= quantity
        if remaining <= 1e-9:
            break

    if remaining > 1e-6:
        raise ValueError(f"稳健供应能力不足，仍缺口 {remaining:.2f} 万方")
    return pd.DataFrame(rows)


def add_financial_columns(allocation: pd.DataFrame, sale_price_yuan_per_m3: float) -> pd.DataFrame:
    result = allocation.copy()
    result["销售收入_万元"] = result["供应量_万方"] * sale_price_yuan_per_m3
    result["总成本_万元"] = result["供应量_万方"] * result["单位成本_元每m3"]
    result["风险调整成本_万元"] = result["供应量_万方"] * result["风险调整成本_元每m3"]
    result["利润_万元"] = result["销售收入_万元"] - result["总成本_万元"]
    result["风险调整利润_万元"] = result["销售收入_万元"] - result["风险调整成本_万元"]
    result["利润率"] = result["利润_万元"] / result["销售收入_万元"]
    return result


def concentration_metrics(allocation: pd.DataFrame, demand_wanfang: float) -> dict[str, float]:
    country = allocation.groupby("国家")["供应量_万方"].sum()
    import_country = country.drop(labels=["中国"], errors="ignore")
    shares = country / demand_wanfang
    import_shares = import_country / max(import_country.sum(), 1e-9)
    return {
        "最大进口国占总需求比例": float(shares.drop(labels=["中国"], errors="ignore").max()),
        "最大进口国占进口比例": float(import_shares.max()),
        "进口来源HHI": float((import_shares**2).sum()),
        "进口国家数": float((import_country > 1e-9).sum()),
    }


def scenario_assessment(allocation: pd.DataFrame, context: BaseContext, reserve_wanfang: float) -> pd.DataFrame:
    rows = []
    countries = [country for country in allocation["国家"].unique() if country != "中国"]
    for country in countries:
        disrupted = float(allocation.loc[allocation["国家"] == country, "供应量_万方"].sum())
        reserve_used = min(reserve_wanfang, disrupted)
        available = context.demand_wanfang - disrupted + reserve_used
        covered = min(available, context.demand_wanfang)
        shortage = max(context.demand_wanfang - available, 0.0)
        rows.append(
            {
                "情景": f"{country}断供",
                "冲击来源": country,
                "受影响供应量_万方": disrupted,
                "应急储备可补充_万方": reserve_used,
                "可满足需求_万方": covered,
                "需求覆盖率": covered / context.demand_wanfang,
                "缺口_万方": shortage,
                "收入损失_万元": shortage * context.sale_price_yuan_per_m3,
            }
        )
    export_control = allocation[allocation["国家"].isin(["美国", "卡塔尔"])]["供应量_万方"].sum() * 0.5
    reserve_used = min(reserve_wanfang, export_control)
    available = context.demand_wanfang - export_control + reserve_used
    covered = min(available, context.demand_wanfang)
    shortage = max(context.demand_wanfang - available, 0.0)
    rows.append(
        {
            "情景": "美国与卡塔尔出口收紧50%",
            "冲击来源": "复合出口管制",
            "受影响供应量_万方": export_control,
            "应急储备可补充_万方": reserve_used,
            "可满足需求_万方": covered,
            "需求覆盖率": covered / context.demand_wanfang,
            "缺口_万方": shortage,
            "收入损失_万元": shortage * context.sale_price_yuan_per_m3,
        }
    )
    return pd.DataFrame(rows)


def expected_shortfall(allocation: pd.DataFrame, context: BaseContext, reserve_wanfang: float) -> float:
    imports = allocation[allocation["国家"] != "中国"].copy()
    imports["预期缺口_万方"] = (
        imports["供应量_万方"] * imports["断供概率"] * imports["断供损失率"]
    )
    return max(float(imports["预期缺口_万方"].sum()) - reserve_wanfang, 0.0)


def build_problem1_comparison(context: BaseContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    p1 = pd.read_csv(PROBLEM1_DIR / "problem1_2027_optimal_plan.csv")
    p1["国家"] = p1["方案"].str.split("：").str[0]
    p1.loc[p1["类型"] == "国内运营", "国家"] = "中国"
    p1["风险调整利润_万元"] = p1["利润_万元"]
    country_risk = build_country_risk_table()[["国家", "断供概率", "断供损失率"]]
    p1 = p1.merge(country_risk, on="国家", how="left")
    p1[["断供概率", "断供损失率"]] = p1[["断供概率", "断供损失率"]].fillna(0.0)
    reserve = 0.0
    scen = scenario_assessment(p1, context, reserve)
    metrics = concentration_metrics(p1, context.demand_wanfang)
    summary = {
        "方案": "问题1经济最优",
        "总收入_万元": float(p1["销售收入_万元"].sum()),
        "总成本_万元": float(p1["总成本_万元"].sum()),
        "利润_万元": float(p1["利润_万元"].sum()),
        "风险调整利润_万元": float(p1["风险调整利润_万元"].sum()),
        "综合利润率": float(p1["利润_万元"].sum() / p1["销售收入_万元"].sum()),
        "预期缺口_万方": expected_shortfall(p1, context, reserve),
        "最低情景覆盖率": float(scen["需求覆盖率"].min()),
        **metrics,
    }
    return pd.DataFrame([summary]), scen


def save_figures(
    allocation: pd.DataFrame,
    comparison: pd.DataFrame,
    scenario_table: pd.DataFrame,
    country_risk: pd.DataFrame,
) -> dict[str, Path]:
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    figures: dict[str, Path] = {}

    mix_path = OUTPUT_DIR / "problem2_supply_mix.png"
    country_mix = allocation.groupby("国家", as_index=False)["供应量_万方"].sum().sort_values("供应量_万方", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.bar(country_mix["国家"], country_mix["供应量_万方"], color=["#4E79A7", "#59A14F", "#F28E2B", "#76B7B2", "#E15759"][: len(country_mix)])
    ax.set_title("问题2稳健供应组合")
    ax.set_ylabel("供应量（万m3）")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(mix_path, dpi=180)
    plt.close(fig)
    figures["稳健供应组合图"] = mix_path

    compare_path = OUTPUT_DIR / "problem2_vs_problem1_metrics.png"
    metrics = comparison.set_index("方案")[["利润_万元", "预期缺口_万方", "最低情景覆盖率", "进口来源HHI"]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, col, color in zip(axes.ravel(), metrics.columns, ["#59A14F", "#E15759", "#4E79A7", "#F28E2B"], strict=True):
        ax.bar(metrics.index, metrics[col], color=color)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(compare_path, dpi=180)
    plt.close(fig)
    figures["方案对比图"] = compare_path

    scenario_path = OUTPUT_DIR / "problem2_scenario_coverage.png"
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(scenario_table["情景"], scenario_table["需求覆盖率"], color="#76B7B2")
    ax.axvline(0.8, color="#E15759", linestyle="--", linewidth=1.2, label="80%覆盖率参考线")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("需求覆盖率")
    ax.set_title("断供与出口管制情景覆盖率")
    ax.legend()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(scenario_path, dpi=180)
    plt.close(fig)
    figures["情景覆盖率图"] = scenario_path

    risk_path = OUTPUT_DIR / "problem2_country_risk.png"
    risk = country_risk.sort_values("综合风险指数", ascending=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.bar(risk["国家"], risk["综合风险指数"], color="#B07AA1")
    ax.set_ylim(0, 1)
    ax.set_ylabel("综合风险指数")
    ax.set_title("进口气源国地缘政治风险")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(risk_path, dpi=180)
    plt.close(fig)
    figures["国家风险图"] = risk_path

    return figures


def write_report(
    context: BaseContext,
    allocation: pd.DataFrame,
    comparison: pd.DataFrame,
    scenario_table: pd.DataFrame,
    country_risk: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    summary_cols = [
        "方案",
        "总收入_万元",
        "总成本_万元",
        "利润_万元",
        "风险调整利润_万元",
        "综合利润率",
        "预期缺口_万方",
        "最低情景覆盖率",
        "最大进口国占总需求比例",
        "最大进口国占进口比例",
        "进口来源HHI",
    ]
    plan_cols = [
        "类型",
        "国家",
        "方案",
        "供应量_万方",
        "单位成本_元每m3",
        "风险调整成本_元每m3",
        "综合风险指数",
        "断供概率",
        "利润_万元",
    ]
    report = [
        "# 问题2：引入地缘政治风险的氦气稳健供应模型",
        "",
        "## 建模思路",
        "",
        "问题1默认各气源国均能按计划供货，因此目标函数可以简化为利润最大化。问题2将气源国断供、出口管制和进口集中度纳入模型，使目标从单纯经济最优转向“利润-供应链稳定性”平衡。",
        "",
        "设 $x_i$ 为第 $i$ 个供应方案的年度供给量，$p$ 为销售价格，$c_i$ 为单位成本，$r_i$ 为综合地缘政治风险指数，$\\pi_i$ 为断供概率，$\\ell_i$ 为断供损失率。风险调整后的单位成本定义为：",
        "",
        "$$",
        "\\tilde c_i=c_i+\\lambda p\\pi_i\\ell_i",
        "$$",
        "",
        "其中 $\\lambda$ 为风险厌恶系数。稳健模型以风险调整利润最大化为目标：",
        "",
        "$$",
        "\\max Z_2=\\sum_i(p-\\tilde c_i)x_i\\times 10^4",
        "$$",
        "",
        "并加入需求满足、供应能力和来源集中度约束：",
        "",
        "$$",
        "\\sum_i x_i=D_{2027},\\quad 0\\le x_i\\le U_i",
        "$$",
        "",
        "$$",
        "\\sum_{i\\in I_k}x_i\\le \\rho D_{2027},\\quad k\\in K",
        "$$",
        "",
        f"其中 $\\rho={MAX_SINGLE_SOURCE_SHARE:.2f}$，表示任一进口气源国占总需求比例不超过 {MAX_SINGLE_SOURCE_SHARE:.0%}。国内弹性增产/储备轮换作为应急保障项引入，正常计划中按较高综合成本计入，避免把其与低成本常规产量混同。",
        "",
        "## 风险参数设定",
        "",
        "综合风险指数由政策管制风险、区域冲突风险、海运通道风险和 2019-2023 年全球 GPR 背景共同构成。由于附件中未给出卡塔尔、澳大利亚、阿尔及利亚和美国的逐国 GPR 序列，逐国参数采用赛题语境下的定性量化评分；全球风险背景来自附件 GPR 指数。",
        "",
        dataframe_to_markdown(country_risk[["国家", "政策管制风险", "区域冲突风险", "海运通道风险", "全球风险背景", "综合风险指数", "断供概率", "断供损失率", "说明"]], float_digits=4),
        "",
        "## 稳健供应方案",
        "",
        dataframe_to_markdown(allocation[plan_cols], float_digits=4),
        "",
        "## 与问题1方案比较",
        "",
        dataframe_to_markdown(comparison[summary_cols], float_digits=4),
        "",
        "## 断供与出口管制情景",
        "",
        dataframe_to_markdown(scenario_table, float_digits=4),
        "",
        "## 可视化结果",
        "",
        f"![稳健供应组合]({figures['稳健供应组合图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![方案指标对比]({figures['方案对比图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![情景覆盖率]({figures['情景覆盖率图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![国家风险]({figures['国家风险图'].relative_to(PROJECT_ROOT)})",
        "",
        "## 结论",
        "",
        "引入地缘政治风险后，卡塔尔虽然仍是低成本来源，但其份额受到集中度约束，模型将部分供应转向国内弹性保障和其他进口来源。相较问题1，问题2的账面利润下降，但进口来源 HHI、最大单一进口来源占比和断供情景下的缺口均有所改善。",
        "",
        "最关键的风险节点是低成本进口来源过度集中：一旦卡塔尔出现断供或与美国出口管制叠加，需求覆盖率会明显下降。因此问题3的长期策略应重点围绕国内提氦产能释放、氦气回收利用、商业储备和低风险来源长期合同展开。",
    ]
    (OUTPUT_DIR / "problem2_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    context, capacity_by_process, routes = build_base_context()
    country_risk = build_country_risk_table()
    options = build_problem2_options(context, capacity_by_process, routes, country_risk)
    allocation = allocate_with_source_cap(options, context.demand_wanfang)
    allocation = add_financial_columns(allocation, context.sale_price_yuan_per_m3)

    planned_flex = float(allocation.loc[allocation["类型"] == "国内弹性保障", "供应量_万方"].sum())
    physical_spare = max(context.domestic_physical_capacity_wanfang - context.domestic_base_wanfang, 0.0)
    emergency_reserve = max(physical_spare - planned_flex, 0.0)

    p1_summary, p1_scenarios = build_problem1_comparison(context)
    p2_scenarios = scenario_assessment(allocation, context, emergency_reserve)
    p2_metrics = concentration_metrics(allocation, context.demand_wanfang)
    p2_summary = {
        "方案": "问题2稳健优化",
        "总收入_万元": float(allocation["销售收入_万元"].sum()),
        "总成本_万元": float(allocation["总成本_万元"].sum()),
        "利润_万元": float(allocation["利润_万元"].sum()),
        "风险调整利润_万元": float(allocation["风险调整利润_万元"].sum()),
        "综合利润率": float(allocation["利润_万元"].sum() / allocation["销售收入_万元"].sum()),
        "预期缺口_万方": expected_shortfall(allocation, context, emergency_reserve),
        "最低情景覆盖率": float(p2_scenarios["需求覆盖率"].min()),
        **p2_metrics,
    }
    comparison = pd.concat([p1_summary, pd.DataFrame([p2_summary])], ignore_index=True)
    p1_scenarios["方案"] = "问题1经济最优"
    p2_scenarios["方案"] = "问题2稳健优化"
    scenario_table = pd.concat([p1_scenarios, p2_scenarios], ignore_index=True)

    allocation.to_csv(OUTPUT_DIR / "problem2_2027_robust_plan.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUTPUT_DIR / "problem2_vs_problem1_summary.csv", index=False, encoding="utf-8-sig")
    scenario_table.to_csv(OUTPUT_DIR / "problem2_scenarios.csv", index=False, encoding="utf-8-sig")
    country_risk.to_csv(OUTPUT_DIR / "problem2_country_risk.csv", index=False, encoding="utf-8-sig")

    figures = save_figures(allocation, comparison, p2_scenarios, country_risk)
    write_report(context, allocation, comparison, scenario_table, country_risk, figures)

    print(f"已生成问题2报告: {OUTPUT_DIR / 'problem2_report.md'}")
    print(f"已生成稳健方案: {OUTPUT_DIR / 'problem2_2027_robust_plan.csv'}")
    print(f"已生成方案比较: {OUTPUT_DIR / 'problem2_vs_problem1_summary.csv'}")


if __name__ == "__main__":
    main()
