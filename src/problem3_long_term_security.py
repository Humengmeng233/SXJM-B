from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from problem1_supply_chain import (
    PROJECT_ROOT,
    TARGET_YEAR,
    build_demand_forecast,
    build_domestic_supply_forecast,
    dataframe_to_markdown,
)
from problem2_geopolitical_risk import build_base_context, build_country_risk_table


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "problem3"
PROBLEM2_DIR = PROJECT_ROOT / "outputs" / "problem2"
YEARS = [2027, 2030, 2035]

SECURITY_WEIGHTS = {
    "self_sufficiency": 0.26,
    "diversification": 0.20,
    "reserve": 0.18,
    "worst_case": 0.26,
    "expected_gap": 0.10,
}

SECURITY_TARGETS = {
    2027: {
        "self_sufficiency": 0.30,
        "max_import_source_share": 0.35,
        "reserve_months": 2.0,
        "worst_case_coverage": 0.75,
        "expected_shortfall_rate": 0.035,
        "import_policy_min": 1.0,
        "recycling_policy_min": 1.0,
    },
    2030: {
        "self_sufficiency": 0.40,
        "max_import_source_share": 0.30,
        "reserve_months": 4.0,
        "worst_case_coverage": 0.82,
        "expected_shortfall_rate": 0.025,
        "import_policy_min": 1.0,
        "recycling_policy_min": 2.0,
    },
    2035: {
        "self_sufficiency": 0.55,
        "max_import_source_share": 0.25,
        "reserve_months": 6.0,
        "worst_case_coverage": 0.90,
        "expected_shortfall_rate": 0.015,
        "import_policy_min": 2.0,
        "recycling_policy_min": 2.0,
    },
}

DOMESTIC_POLICY = {
    0: {
        "name": "维持既有项目",
        "additions": {2027: 0.0, 2030: 120.0, 2035: 260.0},
        "unit_cost": 18.0,
        "fixed_cost": 0.0,
    },
    1: {
        "name": "重点伴生气提氦",
        "additions": {2027: 60.0, 2030: 300.0, 2035: 520.0},
        "unit_cost": 34.0,
        "fixed_cost": 1800.0,
    },
    2: {
        "name": "强增产与低品位资源开发",
        "additions": {2027: 120.0, 2030: 520.0, 2035: 650.0},
        "unit_cost": 52.0,
        "fixed_cost": 5200.0,
    },
}

RECYCLING_POLICY = {
    0: {
        "name": "分散回收",
        "rate": {2027: 0.02, 2030: 0.05, 2035: 0.08},
        "unit_cost": 80.0,
        "fixed_cost": 600.0,
    },
    1: {
        "name": "重点行业闭环回收",
        "rate": {2027: 0.04, 2030: 0.10, 2035: 0.18},
        "unit_cost": 102.0,
        "fixed_cost": 2600.0,
    },
    2: {
        "name": "全国回收网络",
        "rate": {2027: 0.06, 2030: 0.16, 2035: 0.22},
        "unit_cost": 128.0,
        "fixed_cost": 6200.0,
    },
}

IMPORT_POLICY = {
    0: {"name": "成本优先进口", "max_share": 0.42, "premium": 0.0},
    1: {"name": "多元长期合同", "max_share": 0.32, "premium": 8.0},
    2: {"name": "低集中安全进口", "max_share": 0.25, "premium": 18.0},
}

RESERVE_POLICY = {
    0: {"name": "商业周转库存", "months": {2027: 1.0, 2030: 1.5, 2035: 2.0}, "holding_cost": 8.0},
    1: {"name": "基础战略储备", "months": {2027: 2.0, 2030: 3.0, 2035: 4.0}, "holding_cost": 11.0},
    2: {"name": "强化战略储备", "months": {2027: 3.0, 2030: 5.0, 2035: 6.0}, "holding_cost": 14.0},
    3: {"name": "高韧性储备", "months": {2027: 4.0, 2030: 6.0, 2035: 9.0}, "holding_cost": 18.0},
}


@dataclass
class LongTermContext:
    demand_intercept: float
    demand_slope: float
    domestic_intercept: float
    domestic_slope: float
    domestic_capacity_2027: float
    sale_price_2027: float


def build_long_term_context() -> LongTermContext:
    demand_forecast, _ = build_demand_forecast()
    domestic_forecast, _, capacity_by_process = build_domestic_supply_forecast()
    base_context, _, _ = build_base_context()
    return LongTermContext(
        demand_intercept=demand_forecast.intercept,
        demand_slope=demand_forecast.slope,
        domestic_intercept=domestic_forecast.intercept,
        domestic_slope=domestic_forecast.slope,
        domestic_capacity_2027=float(capacity_by_process["2027名义可用产能_万方"].sum()),
        sale_price_2027=base_context.sale_price_yuan_per_m3,
    )


def demand_at(context: LongTermContext, year: int) -> float:
    return max(context.demand_intercept + context.demand_slope * year, 0.0)


def domestic_baseline_at(context: LongTermContext, year: int) -> float:
    trend = max(context.domestic_intercept + context.domestic_slope * year, 0.0)
    capacity_growth = context.domestic_capacity_2027 + 70.0 * max(year - TARGET_YEAR, 0)
    return min(trend, capacity_growth)


def import_country_options(year: int, import_level: int) -> pd.DataFrame:
    country_risk = build_country_risk_table()
    year_factor = 1.0 + 0.012 * (year - TARGET_YEAR)
    cost_rows = [
        {"国家": "卡塔尔", "进口成本_元每m3": 211.1, "相对可得性": 0.46},
        {"国家": "澳大利亚", "进口成本_元每m3": 217.7, "相对可得性": 0.13 + 0.025 * import_level},
        {"国家": "阿尔及利亚", "进口成本_元每m3": 228.5, "相对可得性": 0.18 + 0.030 * import_level},
        {"国家": "美国", "进口成本_元每m3": 241.7, "相对可得性": 0.28 + 0.025 * import_level},
    ]
    options = pd.DataFrame(cost_rows).merge(country_risk[["国家", "综合风险指数", "断供概率", "断供损失率"]], on="国家")
    options["进口成本_元每m3"] = options["进口成本_元每m3"] * year_factor + IMPORT_POLICY[import_level]["premium"]
    return options.sort_values("进口成本_元每m3").reset_index(drop=True)


def allocate_imports(import_need: float, demand: float, import_level: int, year: int) -> tuple[pd.DataFrame, float]:
    options = import_country_options(year, import_level)
    if import_need <= 1e-9:
        empty = options.head(0).copy()
        empty["供应量_万方"] = pd.Series(dtype=float)
        return empty, 0.0

    max_source_quantity = IMPORT_POLICY[import_level]["max_share"] * demand
    rows: list[dict[str, Any]] = []
    remaining = import_need
    total_availability = float(options["相对可得性"].sum())
    availability_scale = max(import_need * 1.08 / total_availability, demand * 0.18)

    for _, option in options.iterrows():
        country_capacity = min(max_source_quantity, option["相对可得性"] * availability_scale)
        quantity = min(remaining, country_capacity)
        if quantity > 1e-9:
            rows.append({**option.to_dict(), "供应量_万方": quantity})
            remaining -= quantity
        if remaining <= 1e-9:
            break

    if remaining > 1e-6:
        expensive = options.sort_values("综合风险指数").iloc[0]
        rows.append({**expensive.to_dict(), "供应量_万方": remaining, "进口成本_元每m3": expensive["进口成本_元每m3"] + 35.0})
        remaining = 0.0

    return pd.DataFrame(rows), remaining


def calculate_security_metrics(
    demand: float,
    domestic_supply: float,
    recycling_supply: float,
    reserve_quantity: float,
    reserve_months: float,
    imports: pd.DataFrame,
) -> dict[str, float]:
    non_import_supply = domestic_supply + recycling_supply
    import_total = float(imports["供应量_万方"].sum()) if not imports.empty else 0.0
    import_shares = imports["供应量_万方"] / max(import_total, 1e-9)
    hhi = float((import_shares**2).sum())
    country_quantities = imports.set_index("国家")["供应量_万方"] if not imports.empty else pd.Series(dtype=float)
    max_import_country = float(country_quantities.max()) if not country_quantities.empty else 0.0

    expected_gap = 0.0
    for _, row in imports.iterrows():
        expected_gap += row["供应量_万方"] * row["断供概率"] * row["断供损失率"]
    expected_shortfall = max(expected_gap - reserve_quantity, 0.0)

    worst_single_shortfall = max(max_import_country - reserve_quantity, 0.0)
    worst_case_coverage = 1.0 - worst_single_shortfall / demand
    compound_qatar_us = float(country_quantities.reindex(["卡塔尔", "美国"]).fillna(0.0).sum()) * 0.5
    compound_coverage = 1.0 - max(compound_qatar_us - reserve_quantity, 0.0) / demand

    self_sufficiency = non_import_supply / demand
    max_import_source_share = max_import_country / demand
    expected_shortfall_rate = expected_shortfall / demand

    diversification_score = max(0.0, min(1.0, (0.55 - hhi) / 0.30))
    reserve_score = min(reserve_months / 6.0, 1.0)
    expected_gap_score = max(0.0, 1.0 - expected_shortfall_rate / 0.06)
    security_score = (
        SECURITY_WEIGHTS["self_sufficiency"] * min(self_sufficiency / 0.60, 1.0)
        + SECURITY_WEIGHTS["diversification"] * diversification_score
        + SECURITY_WEIGHTS["reserve"] * reserve_score
        + SECURITY_WEIGHTS["worst_case"] * min(worst_case_coverage, compound_coverage)
        + SECURITY_WEIGHTS["expected_gap"] * expected_gap_score
    )

    return {
        "自给与回收率": self_sufficiency,
        "进口来源HHI": hhi,
        "最大进口国占总需求比例": max_import_source_share,
        "储备覆盖月数": reserve_months,
        "单一最大来源断供覆盖率": worst_case_coverage,
        "美卡复合收紧覆盖率": compound_coverage,
        "预期缺口率": expected_shortfall_rate,
        "供应安全评分": security_score,
    }


def evaluate_policy(context: LongTermContext, year: int, domestic_level: int, recycling_level: int, import_level: int, reserve_level: int) -> dict[str, Any]:
    demand = demand_at(context, year)
    base_domestic = domestic_baseline_at(context, year)
    domestic_addition = DOMESTIC_POLICY[domestic_level]["additions"][year]
    domestic_supply = min(base_domestic + domestic_addition, demand)
    recycling_supply = min(RECYCLING_POLICY[recycling_level]["rate"][year] * demand, max(demand - domestic_supply, 0.0))
    import_need = max(demand - domestic_supply - recycling_supply, 0.0)
    imports, unmet = allocate_imports(import_need, demand, import_level, year)
    reserve_months = RESERVE_POLICY[reserve_level]["months"][year]
    reserve_quantity = demand * reserve_months / 12.0

    base_domestic_cost = domestic_supply * 12.0
    added_domestic_cost = domestic_addition * DOMESTIC_POLICY[domestic_level]["unit_cost"] + DOMESTIC_POLICY[domestic_level]["fixed_cost"]
    recycling_cost = recycling_supply * RECYCLING_POLICY[recycling_level]["unit_cost"] + RECYCLING_POLICY[recycling_level]["fixed_cost"]
    import_cost = float((imports["供应量_万方"] * imports["进口成本_元每m3"]).sum()) if not imports.empty else 0.0
    reserve_cost = reserve_quantity * RESERVE_POLICY[reserve_level]["holding_cost"]
    total_cost = base_domestic_cost + added_domestic_cost + recycling_cost + import_cost + reserve_cost

    metrics = calculate_security_metrics(demand, domestic_supply, recycling_supply, reserve_quantity, reserve_months, imports)
    targets = SECURITY_TARGETS[year]
    target_penalty = 0.0
    target_penalty += max(targets["self_sufficiency"] - metrics["自给与回收率"], 0.0) / targets["self_sufficiency"]
    target_penalty += max(metrics["最大进口国占总需求比例"] - targets["max_import_source_share"], 0.0) / targets["max_import_source_share"]
    target_penalty += max(targets["reserve_months"] - metrics["储备覆盖月数"], 0.0) / targets["reserve_months"]
    target_penalty += max(targets["worst_case_coverage"] - metrics["单一最大来源断供覆盖率"], 0.0) / targets["worst_case_coverage"]
    target_penalty += max(metrics["预期缺口率"] - targets["expected_shortfall_rate"], 0.0) / targets["expected_shortfall_rate"]
    target_penalty += max(targets["import_policy_min"] - import_level, 0.0) / max(targets["import_policy_min"], 1.0)
    target_penalty += max(targets["recycling_policy_min"] - recycling_level, 0.0) / max(targets["recycling_policy_min"], 1.0)

    return {
        "年份": year,
        "需求量_万方": demand,
        "国内常规供给_万方": base_domestic,
        "国内增产_万方": domestic_addition,
        "国内总供给_万方": domestic_supply,
        "回收供给_万方": recycling_supply,
        "进口供给_万方": import_need - unmet,
        "战略储备规模_万方": reserve_quantity,
        "国内增产路径": DOMESTIC_POLICY[domestic_level]["name"],
        "回收路径": RECYCLING_POLICY[recycling_level]["name"],
        "进口路径": IMPORT_POLICY[import_level]["name"],
        "储备路径": RESERVE_POLICY[reserve_level]["name"],
        "国内增产等级": domestic_level,
        "回收等级": recycling_level,
        "进口多元等级": import_level,
        "储备等级": reserve_level,
        "总年度成本_万元": total_cost,
        "目标违约度": target_penalty,
        **metrics,
    }


def enumerate_policy_space(context: LongTermContext) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    rows = []
    import_allocations: dict[int, pd.DataFrame] = {}
    for year in YEARS:
        candidates = []
        for domestic_level in DOMESTIC_POLICY:
            for recycling_level in RECYCLING_POLICY:
                for import_level in IMPORT_POLICY:
                    for reserve_level in RESERVE_POLICY:
                        candidate = evaluate_policy(context, year, domestic_level, recycling_level, import_level, reserve_level)
                        candidates.append(candidate)
                        rows.append(candidate)
        table = pd.DataFrame(candidates)
        feasible = table[table["目标违约度"] <= 1e-9].copy()
        if feasible.empty:
            chosen = table.sort_values(["目标违约度", "供应安全评分", "总年度成本_万元"], ascending=[True, False, True]).iloc[0]
        else:
            chosen = feasible.sort_values("总年度成本_万元").iloc[0]
        imports, _ = allocate_imports(
            float(chosen["进口供给_万方"]),
            float(chosen["需求量_万方"]),
            int(chosen["进口多元等级"]),
            year,
        )
        imports["年份"] = year
        import_allocations[year] = imports
    return pd.DataFrame(rows), import_allocations


def select_strategy(policy_space: pd.DataFrame) -> pd.DataFrame:
    selected = []
    for year in YEARS:
        year_space = policy_space[policy_space["年份"] == year].copy()
        feasible = year_space[year_space["目标违约度"] <= 1e-9]
        if feasible.empty:
            chosen = year_space.sort_values(["目标违约度", "供应安全评分", "总年度成本_万元"], ascending=[True, False, True]).iloc[0]
        else:
            chosen = feasible.sort_values("总年度成本_万元").iloc[0]
        selected.append(chosen)
    return pd.DataFrame(selected).reset_index(drop=True)


def build_scenario_table(strategy: pd.DataFrame, import_allocations: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for _, plan in strategy.iterrows():
        imports = import_allocations[int(plan["年份"])]
        reserve = float(plan["战略储备规模_万方"])
        demand = float(plan["需求量_万方"])
        for _, source in imports.iterrows():
            disrupted = float(source["供应量_万方"])
            shortage = max(disrupted - reserve, 0.0)
            rows.append(
                {
                    "年份": int(plan["年份"]),
                    "情景": f"{source['国家']}断供",
                    "受影响供应_万方": disrupted,
                    "储备可补充_万方": min(reserve, disrupted),
                    "缺口_万方": shortage,
                    "需求覆盖率": 1.0 - shortage / demand,
                }
            )
        qatar_us = float(imports.loc[imports["国家"].isin(["卡塔尔", "美国"]), "供应量_万方"].sum()) * 0.5
        shortage = max(qatar_us - reserve, 0.0)
        rows.append(
            {
                "年份": int(plan["年份"]),
                "情景": "美国与卡塔尔出口收紧50%",
                "受影响供应_万方": qatar_us,
                "储备可补充_万方": min(reserve, qatar_us),
                "缺口_万方": shortage,
                "需求覆盖率": 1.0 - shortage / demand,
            }
        )
    return pd.DataFrame(rows)


def marginal_effect_table(context: LongTermContext) -> pd.DataFrame:
    baseline = evaluate_policy(context, 2035, 0, 0, 0, 0)
    rows = []
    levers = [
        ("国内增产", (1, 0, 0, 0), (2, 0, 0, 0)),
        ("多元进口", (0, 0, 1, 0), (0, 0, 2, 0)),
        ("高效回收", (0, 1, 0, 0), (0, 2, 0, 0)),
        ("战略储备", (0, 0, 0, 1), (0, 0, 0, 2)),
    ]
    for lever, medium, high in levers:
        for label, levels in [("中等强化", medium), ("高强度强化", high)]:
            scenario = evaluate_policy(context, 2035, *levels)
            score_delta = scenario["供应安全评分"] - baseline["供应安全评分"]
            cost_delta = scenario["总年度成本_万元"] - baseline["总年度成本_万元"]
            rows.append(
                {
                    "政策工具": lever,
                    "强度": label,
                    "安全评分提升": score_delta,
                    "成本变化_万元": cost_delta,
                    "每万元增支安全收益": score_delta / cost_delta if cost_delta > 1e-9 else np.nan,
                    "是否兼具降本": "是" if cost_delta < 0 else "否",
                    "自给与回收率提升": scenario["自给与回收率"] - baseline["自给与回收率"],
                    "最低覆盖率提升": scenario["单一最大来源断供覆盖率"] - baseline["单一最大来源断供覆盖率"],
                }
            )
    return pd.DataFrame(rows)


def save_figures(strategy: pd.DataFrame, scenario_table: pd.DataFrame, marginal: pd.DataFrame) -> dict[str, Path]:
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Heiti TC", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    figures: dict[str, Path] = {}

    mix_path = OUTPUT_DIR / "problem3_supply_structure.png"
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(strategy))
    width = 0.58
    components = [
        ("国内总供给_万方", "#59A14F", "国内供给"),
        ("回收供给_万方", "#76B7B2", "回收利用"),
        ("进口供给_万方", "#4E79A7", "进口供给"),
    ]
    bottom = np.zeros(len(strategy))
    for col, color, label in components:
        ax.bar(x, strategy[col], width, bottom=bottom, label=label, color=color)
        bottom += strategy[col].to_numpy()
    ax.set_xticks(x, strategy["年份"].astype(str))
    ax.set_ylabel("供应量（万m3）")
    ax.set_title("长期安全供应结构")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(mix_path, dpi=180)
    plt.close(fig)
    figures["供应结构图"] = mix_path

    metrics_path = OUTPUT_DIR / "problem3_security_metrics.png"
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    metric_specs = [
        ("自给与回收率", "自给与回收率", "#59A14F"),
        ("最大进口国占总需求比例", "最大进口国占比", "#E15759"),
        ("储备覆盖月数", "储备覆盖月数", "#F28E2B"),
        ("供应安全评分", "供应安全评分", "#4E79A7"),
    ]
    for ax, (col, title, color) in zip(axes.ravel(), metric_specs, strict=True):
        ax.plot(strategy["年份"], strategy[col], marker="o", linewidth=2.0, color=color)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(metrics_path, dpi=180)
    plt.close(fig)
    figures["安全指标图"] = metrics_path

    scenario_path = OUTPUT_DIR / "problem3_scenario_coverage.png"
    fig, ax = plt.subplots(figsize=(10, 5.4))
    pivot = scenario_table.pivot_table(index="情景", columns="年份", values="需求覆盖率", aggfunc="min")
    pivot.plot(kind="barh", ax=ax, color=["#76B7B2", "#4E79A7", "#F28E2B"])
    ax.axvline(0.90, color="#E15759", linestyle="--", linewidth=1.2, label="90%参考线")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("需求覆盖率")
    ax.set_title("长期策略下风险情景覆盖率")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(scenario_path, dpi=180)
    plt.close(fig)
    figures["情景覆盖率图"] = scenario_path

    marginal_path = OUTPUT_DIR / "problem3_marginal_effect.png"
    high = marginal[marginal["强度"] == "高强度强化"].sort_values("安全评分提升", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.barh(high["政策工具"], high["安全评分提升"], color="#B07AA1")
    ax.set_xlabel("2035年安全评分提升")
    ax.set_title("单项政策工具边际安全贡献")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(marginal_path, dpi=180)
    plt.close(fig)
    figures["边际效果图"] = marginal_path

    return figures


def write_report(
    strategy: pd.DataFrame,
    imports: pd.DataFrame,
    scenarios: pd.DataFrame,
    marginal: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    target_table = pd.DataFrame.from_dict(SECURITY_TARGETS, orient="index").reset_index().rename(
        columns={
            "index": "年份",
            "self_sufficiency": "自给与回收率下限",
            "max_import_source_share": "最大进口国占总需求上限",
            "reserve_months": "储备覆盖月数下限",
            "worst_case_coverage": "断供情景覆盖率下限",
            "expected_shortfall_rate": "预期缺口率上限",
            "import_policy_min": "进口多元等级下限",
            "recycling_policy_min": "回收体系等级下限",
        }
    )
    strategy_cols = [
        "年份",
        "需求量_万方",
        "国内总供给_万方",
        "回收供给_万方",
        "进口供给_万方",
        "战略储备规模_万方",
        "自给与回收率",
        "最大进口国占总需求比例",
        "储备覆盖月数",
        "单一最大来源断供覆盖率",
        "供应安全评分",
        "总年度成本_万元",
    ]
    path_cols = ["年份", "国内增产路径", "回收路径", "进口路径", "储备路径"]
    import_cols = ["年份", "国家", "供应量_万方", "进口成本_元每m3", "综合风险指数", "断供概率"]

    report = [
        "# 问题3：氦气长期安全供应策略模型",
        "",
        "## 建模思路",
        "",
        "问题3以供应安全为首要目标，不再只求单一年份采购成本最低，而是将国内增产、进口多元化、高效回收和战略储备视为四类可调政策工具，在 2027、2030、2035 三个阶段形成长期保障路径。",
        "",
        "设阶段 $t\\in T$，需求为 $D_t$，国内常规供给为 $g_t$，国内新增能力为 $a_t$，回收供给为 $h_t$，从进口来源 $k$ 获得的供给为 $m_{kt}$，战略储备规模为 $s_t$。年度供需平衡为：",
        "",
        "$$",
        "g_t+a_t+h_t+\\sum_k m_{kt}=D_t",
        "$$",
        "",
        "供应安全综合评分定义为：",
        "",
        "$$",
        "S_t=0.26A_t+0.20B_t+0.18R_t+0.26W_t+0.10E_t",
        "$$",
        "",
        "其中 $A_t$ 表示自给与回收能力，$B_t$ 表示进口多元化，$R_t$ 表示储备覆盖能力，$W_t$ 表示最严重断供情景覆盖率，$E_t$ 表示预期缺口控制能力。进口集中度采用 HHI：",
        "",
        "$$",
        "HHI_t=\\sum_k\\left(\\frac{m_{kt}}{\\sum_jm_{jt}}\\right)^2",
        "$$",
        "",
        "在求解上采用安全阈值优先的分阶段枚举模型：先筛选满足自给率、最大进口来源占比、储备月数、风险情景覆盖率、预期缺口率、进口多元等级和回收体系等级约束的方案，再在可行方案中选择年度总成本最低的组合。若某阶段无完全可行方案，则选择阈值违约度最小且安全评分较高的方案。",
        "",
        "## 阶段性安全阈值",
        "",
        dataframe_to_markdown(target_table, float_digits=4),
        "",
        "## 最优长期策略",
        "",
        dataframe_to_markdown(strategy[path_cols], float_digits=2),
        "",
        dataframe_to_markdown(strategy[strategy_cols], float_digits=4),
        "",
        "## 进口来源配置",
        "",
        dataframe_to_markdown(imports[import_cols], float_digits=4),
        "",
        "## 风险情景验证",
        "",
        dataframe_to_markdown(scenarios, float_digits=4),
        "",
        "## 政策工具边际效果",
        "",
        "以 2035 年维持既有项目、成本优先进口、分散回收和商业库存为基准，分别强化单项政策工具，得到如下边际改善：",
        "",
        dataframe_to_markdown(marginal, float_digits=4),
        "",
        "## 可视化结果",
        "",
        f"![长期安全供应结构]({figures['供应结构图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![安全指标变化]({figures['安全指标图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![风险情景覆盖率]({figures['情景覆盖率图'].relative_to(PROJECT_ROOT)})",
        "",
        f"![政策边际效果]({figures['边际效果图'].relative_to(PROJECT_ROOT)})",
        "",
        "## 策略结论",
        "",
        "第一，短期应把问题2的稳健方案作为过渡基础，优先落实多元长期合同和基础战略储备，避免低成本进口来源过度集中。2027 年策略重点不是追求高自给率，而是把最大进口国占比压到安全阈值内，并使单一来源断供时仍具备基本覆盖能力。",
        "",
        "第二，中期应把国内伴生气提氦与重点行业闭环回收并行推进。国内增产提升的是基础供给韧性，回收体系提升的是需求侧弹性，两者叠加后可以明显降低进口依赖，并减少储备对单一突发情景的压力。",
        "",
        "第三，长期安全方案应形成“国内增产为底座、回收体系为缓冲、多元进口为补充、战略储备兜底”的组合。到 2035 年，模型建议采用强增产、全国回收网络、低集中进口和强化战略储备，使自给与回收率超过中长期安全阈值，并在主要进口来源断供情景下保持较高需求覆盖率。",
    ]
    (OUTPUT_DIR / "problem3_report.md").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    context = build_long_term_context()
    policy_space, selected_imports = enumerate_policy_space(context)
    strategy = select_strategy(policy_space)

    import_frames = []
    for _, row in strategy.iterrows():
        imports, _ = allocate_imports(float(row["进口供给_万方"]), float(row["需求量_万方"]), int(row["进口多元等级"]), int(row["年份"]))
        imports["年份"] = int(row["年份"])
        import_frames.append(imports)
    imports = pd.concat(import_frames, ignore_index=True)
    selected_imports = {year: imports[imports["年份"] == year].copy() for year in YEARS}
    scenarios = build_scenario_table(strategy, selected_imports)
    marginal = marginal_effect_table(context)

    policy_space.to_csv(OUTPUT_DIR / "problem3_policy_space.csv", index=False, encoding="utf-8-sig")
    strategy.to_csv(OUTPUT_DIR / "problem3_long_term_strategy.csv", index=False, encoding="utf-8-sig")
    imports.to_csv(OUTPUT_DIR / "problem3_import_allocation.csv", index=False, encoding="utf-8-sig")
    scenarios.to_csv(OUTPUT_DIR / "problem3_scenarios.csv", index=False, encoding="utf-8-sig")
    marginal.to_csv(OUTPUT_DIR / "problem3_marginal_effect.csv", index=False, encoding="utf-8-sig")

    figures = save_figures(strategy, scenarios, marginal)
    write_report(strategy, imports, scenarios, marginal, figures)

    print(f"已生成问题3报告: {OUTPUT_DIR / 'problem3_report.md'}")
    print(f"已生成长期策略表: {OUTPUT_DIR / 'problem3_long_term_strategy.csv'}")
    print(f"已生成情景验证表: {OUTPUT_DIR / 'problem3_scenarios.csv'}")


if __name__ == "__main__":
    main()
