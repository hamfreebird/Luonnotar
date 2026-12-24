#!/usr/bin/env python3
"""Regenerate the report charts from the archived measurement snapshots.

Requires Python 3.10+, matplotlib and a CJK font available on Windows.
No network access and no model weights are needed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CHARTS = HERE / "charts"
CHARTS.mkdir(exist_ok=True)

FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
if FONT_PATH.exists():
    fm.fontManager.addfont(str(FONT_PATH))
    FONT_NAME = fm.FontProperties(fname=str(FONT_PATH)).get_name()
else:
    FONT_NAME = "DejaVu Sans"

plt.rcParams.update(
    {
        "font.family": FONT_NAME,
        "axes.unicode_minus": False,
        "figure.facecolor": "#fbfaf7",
        "axes.facecolor": "#fbfaf7",
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#1e293b",
        "text.color": "#0f172a",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "axes.titleweight": "bold",
        "figure.dpi": 140,
    }
)

BLUE = "#2563eb"
TEAL = "#0d9488"
SKY = "#0284c7"
GREEN = "#059669"
AMBER = "#d97706"
PURPLE = "#7c3aed"
RED = "#dc2626"
SLATE = "#475569"
MUTED = "#64748b"


def load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def save(fig, stem: str) -> None:
    fig.savefig(CHARTS / f"{stem}.png", dpi=180, bbox_inches="tight")
    fig.savefig(CHARTS / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def footnote(fig, text: str, y: float = 0.012) -> None:
    fig.text(
        0.012,
        y,
        text,
        ha="left",
        va="bottom",
        fontsize=9.1,
        color=MUTED,
        wrap=True,
    )


stream = load("final-16k-stream.json")
nonstream = load("final-16k-nonstream.json")
short = load("final-16k-short.json")
eight = load("baseline-8k-nonstream.json")


# ---------------------------------------------------------------------------
# Figure 1: final strict 16K measurement, per question, both delivery modes.
# ---------------------------------------------------------------------------
def figure_final_16k() -> None:
    q_short = ["Q1 自我介绍", "Q2 擅长什么", "Q3 使用注意"]
    ns = [r["visible_tok_s"] for r in nonstream["results"]]
    st = [r["visible_tok_s"] for r in stream["results"]]
    x = list(range(len(q_short)))
    width = 0.33

    fig, ax = plt.subplots(figsize=(11.6, 6.4))
    bars1 = ax.bar(
        [i - width / 2 for i in x],
        ns,
        width,
        label=f"非流式 · 平均 {nonstream['mean_visible_tok_s']:.3f} tok/s",
        color=BLUE,
        zorder=3,
    )
    bars2 = ax.bar(
        [i + width / 2 for i in x],
        st,
        width,
        label=f"流式 · 平均 {stream['mean_visible_tok_s']:.3f} tok/s",
        color=TEAL,
        zorder=3,
    )
    for bars in (bars1, bars2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.10,
                f"{b.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
            )

    ax.axhline(5.0, color=RED, ls=(0, (6, 4)), lw=2.0, zorder=4)
    ax.text(
        2.46,
        5.08,
        "原定硬目标 5.0 tok/s：未达，约差 2.23×",
        ha="right",
        va="bottom",
        color=RED,
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xticks(x, q_short)
    ax.set_ylim(0, 6.0)
    ax.set_ylabel("可见正文 token / 完整请求墙钟（tok/s）")
    ax.set_title(
        "Luonnotar 当前最佳默认：严格 16K 真实多轮，流式与非流式一致约 2.25 tok/s",
        fontsize=14.5,
        pad=14,
    )
    ax.grid(axis="y", alpha=0.20, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5, ncol=2)
    footnote(
        fig,
        "协议：当前默认（GPU 6500 MiB、layers、CPU 4组预取、DFlash 关、直接正文通道、全稠密 KV、无 WARM_STATE）。\n"
        "真实 prior turn 预热约 506–514 s 被排除在最终指标之外；Q1–Q3 均已 finish=stop，reasoning=0。",
        0.012,
    )
    fig.subplots_adjust(bottom=0.22)
    save(fig, "fig1_final_16k_strict")

    with (DATA / "fig1_final_16k.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["question", "mode", "visible_tok_s", "wall_s", "visible_tokens"])
        for mode, rows in (("nonstream", nonstream["results"]), ("stream", stream["results"])):
            for q, r in zip(q_short, rows):
                w.writerow([q, mode, f"{r['visible_tok_s']:.9f}", r["wall_s"], r["visible_tokens"]])


# ---------------------------------------------------------------------------
# Figure 2: the difference between strict default measurements and special
# historical protocols. These values must not be presented as one benchmark.
# ---------------------------------------------------------------------------
def figure_workload_landscape() -> None:
    # Derived from final short JSON using the Muse tokenizer; see report text.
    visible_short = 206
    short_visible_tps = visible_short / short["wall_s"]
    rows = [
        ("16K 严格真实多轮 · 非流式（最终默认）", nonstream["mean_visible_tok_s"], "严格协议", BLUE),
        ("16K 严格真实多轮 · 流式（最终默认）", stream["mean_visible_tok_s"], "严格协议", TEAL),
        ("8K 严格真实多轮 · 非流式（旧默认，报告项）", eight["mean_visible_tok_s"], "严格协议", SKY),
        ("短问题“介绍一下你自己” · 16K预设/冷启动（最终）", short_visible_tps, "短请求", GREEN),
        ("512 事实型 raw 续写 · DFlash 自适应（历史）", 5.8, "DFlash 历史", AMBER),
        ("512 高确定性重复 prompt · DFlash（历史）", 10.61, "DFlash 历史", "#b45309"),
        ("128K 固定检索 · warm+稀疏近似（历史协议）", 10.33, "warm/稀疏历史", PURPLE),
        ("64K 固定检索 · warm+稀疏近似（历史协议）", 10.75, "warm/稀疏历史", "#6d28d9"),
    ]
    rows = rows[::-1]
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [r[3] for r in rows]
    fig, ax = plt.subplots(figsize=(15.5, 7.8))
    bars = ax.barh(labels, values, color=colors, height=0.62, zorder=3)
    for b, v in zip(bars, values):
        ax.text(v + 0.16, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=10.5, fontweight="bold")
    ax.axvline(5.0, color=RED, ls=(0, (6, 4)), lw=1.8, zorder=4)
    ax.text(5.08, 7.55, "原定 16K 硬目标 5", color=RED, fontsize=10, va="top")
    ax.set_xlim(0, 12.1)
    ax.set_xlabel("报告口径的端到端/生成吞吐（tok/s）")
    ax.set_title("同一个模型，不同协议的吞吐不可混为同一指标", fontsize=15, pad=13)
    ax.grid(axis="x", alpha=0.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [
        Patch(color=BLUE, label="最终严格真实多轮"),
        Patch(color=SKY, label="旧配置严格报告"),
        Patch(color=GREEN, label="冷启动短请求"),
        Patch(color=AMBER, label="DFlash 投机，高确定性负载"),
        Patch(color=PURPLE, label="warm state + 近似稀疏，非严格协议"),
    ]
    ax.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=9.5,
    )
    footnote(
        fig,
        "高值不是当前真实对话默认：DFlash 结果依赖草稿接受率；64K/128K 使用固定检索 fixture、预热状态被排除且启用近似稀疏全局 attention，\n"
        "只验证了固定 needle，不能作为通用质量或严格端到端吞吐。8K/短请求仅供参考；16K 是唯一硬验收场景。数值来自归档内研究报告/结果文件。",
        0.012,
    )
    fig.subplots_adjust(bottom=0.20, left=0.315, right=0.74)
    save(fig, "fig2_workload_protocol_landscape")

    with (DATA / "fig2_workloads.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label", "tok_s", "group"])
        for r in rows[::-1]:
            w.writerow([r[0], f"{r[1]:.6f}", r[2]])


# ---------------------------------------------------------------------------
# Figure 3: back-of-the-envelope bandwidth ceiling for the dense model.
# ---------------------------------------------------------------------------
def figure_bandwidth_gap() -> None:
    main_lnf_gb = 14_802_845_696 / 1e9  # decimal GB to match GB/s
    decode_tokens = sum(r["usage_completion_tokens"] for r in nonstream["results"])
    decode_seconds = sum(r["timings"]["decode_seconds"] for r in nonstream["results"])
    decode_tps = decode_tokens / decode_seconds
    observed_equiv_bw = decode_tps * main_lnf_gb
    target_bw = 5.0 * main_lnf_gb

    fig, ax = plt.subplots(figsize=(11.2, 6.0))
    labels = ["当前最终非流式 decode\n（约 2.44 usage tok/s）", "原定 5 tok/s 目标\n（同一近似）"]
    values = [observed_equiv_bw, target_bw]
    bars = ax.bar(labels, values, color=[BLUE, RED], width=0.48, zorder=3)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"≈ {v:.1f} GB/s", ha="center", fontsize=12, fontweight="bold")
    ax.axhline(35.0, color=SLATE, ls="--", lw=1.8, zorder=4)
    ax.text(
        0.015,
        0.97,
        "虚线：历史瓶颈诊断测得 CPU 读权重约 35 GB/s",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=SLATE,
        fontsize=10,
    )
    ax.set_ylim(0, 88)
    ax.set_ylabel("等效主权重读取带宽（GB/s）")
    ax.set_title("Dense 的物理瓶颈：每 token 几乎要扫过 14.8 GB 主权重", fontsize=14.7, pad=14)
    ax.grid(axis="y", alpha=0.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    footnote(
        fig,
        "推导（非新增实测）：主 LNF 14.803 GB × decode 速度（431 usage tokens / 176.84 s decode = 2.438 tok/s）≈ 36.1 GB/s；\n"
        "5 tok/s 需约 74.0 GB/s。未计激活、KV、输出头多次读取；只说明量级与为何微优化难以填补约 2× 的差距。",
        0.012,
    )
    fig.subplots_adjust(bottom=0.21)
    save(fig, "fig3_dense_bandwidth_gap")

    with (DATA / "fig3_bandwidth.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "decode_tokens_per_s", "equivalent_GB_s", "note"])
        w.writerow(["final_nonstream_observed", f"{decode_tps:.6f}", f"{observed_equiv_bw:.3f}", "431 usage tokens / decode seconds"])
        w.writerow(["target_5_tok_s", "5.0", f"{target_bw:.3f}", "same approximate weight bytes per token"])
        w.writerow(["cpu_diagnostic", "", "35.0", "historical measured CPU weight-reading bandwidth"])


# ---------------------------------------------------------------------------
# Figure 4: public cross-framework numbers. Deliberately NOT a ranking.
# ---------------------------------------------------------------------------
def figure_public_landscape() -> None:
    points = [
        dict(
            x=nonstream["mean_visible_tok_s"],
            xerr=None,
            y="Luonnotar（本机实测）\nA750 8GB · Muse-Glimmer 30B Q4_K · 16K 严格端到端",
            group="本机本模型实测",
            color=BLUE,
            marker="o",
        ),
        dict(
            x=20.81,
            xerr=None,
            y="llama.cpp PR #34832 基线\nArc Pro B60 24GB · Muse-Glimmer 30B · 8K tg128 decode",
            group="llama.cpp 公开PR（未合并）",
            color=AMBER,
            marker="s",
        ),
        dict(
            x=21.08,
            xerr=None,
            y="llama.cpp PR #34832 候选\nArc Pro B60 24GB · Muse-Glimmer 30B · 8K tg128 decode",
            group="llama.cpp 公开PR（未合并）",
            color=AMBER,
            marker="s",
        ),
        dict(
            x=(12.7 + 14.8) / 2,
            xerr=(14.8 - 12.7) / 2,
            y="上游 Strata v0.2.10（不是 XeStrata）\nA750 8GB · Qwen3.8 IQ3_S · 128K + DFlash2（12.7–14.8）",
            group="上游 Strata（不同项目）",
            color="#64748b",
            marker="D",
        ),
        dict(
            x=145.2,
            xerr=None,
            y="XeStrata xe0.2.23-4 官方表\nArc Pro B70 32GB · Qwen4-35B-A3B MIX2 · 32K decode",
            group="XeStrata 官方发布说明",
            color=GREEN,
            marker="^",
        ),
    ]
    fig, ax = plt.subplots(figsize=(14, 7.7))
    for p in points:
        ax.errorbar(
            p["x"], p["y"], xerr=p["xerr"], fmt=p["marker"], color=p["color"], ecolor=p["color"],
            elinewidth=2.3, capsize=5, ms=11, linestyle="none", zorder=4
        )
        if p["xerr"] is None:
            ax.text(p["x"] * 1.13, p["y"], f"{p['x']:.2f}", va="center", ha="left", fontsize=10.5, color=p["color"], fontweight="bold")
        else:
            ax.text(p["x"] * 1.13, p["y"], "12.7–14.8", va="center", ha="left", fontsize=10.5, color=p["color"], fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(1.5, 330)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("公开报告的生成吞吐（token/s；对数横轴）")
    ax.set_title("跨框架公开性能点：模型、硬件、上下文和分母都不同，不能当作同条件排名", fontsize=14, pad=14)
    ax.grid(axis="x", which="major", alpha=0.2, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(5.0, color=RED, ls=":", lw=1.4, zorder=1)
    handles = []
    seen = set()
    for p in points:
        if p["group"] not in seen:
            seen.add(p["group"])
            handles.append(Line2D([0], [0], marker=p["marker"], color="none", markerfacecolor=p["color"], markeredgecolor=p["color"], markersize=9, label=p["group"]))
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="#fbfaf7", edgecolor="none", fontsize=9)
    footnote(
        fig,
        "蓝：本机 Arc A750，Luonnotar 最终 16K 严格真实多轮可见端到端（2.246 tok/s）。橙：llama.cpp 开放 PR #34832 表中 Arc Pro B60；\n"
        "PR 文字称 Muse-Glimmer 为 MoE 且命令写 UD-Q5_K_M、表格写 Q4_K Medium 17.86 GiB，与官方 dense Q4_K 15.686 GB 不一致，仅作公开线索，非发布版结果。\n"
        "灰：XeStrata 的上游 Strata v0.2.10 在 A750 的 DFlash2 解码声明，不是 XeStrata 的实测。绿：XeStrata 官方 xe0.2.23-4 表中 Qwen4-35B-A3B MIX2。",
        0.008,
    )
    fig.subplots_adjust(bottom=0.235, left=0.33)
    save(fig, "fig4_public_cross_framework")

    with (DATA / "fig4_public_reports.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["framework", "hardware", "model", "workload", "reported_tok_s", "comparability"])
        w.writerow(["Luonnotar 0.1.0a0 (本地实测)", "Arc A750 8GB / i5-12490F / 31.82GiB RAM", "Muse-Glimmer 1.5 30B Q4_K", "16K严格真实多轮，流式/非流式可见端到端", f"{nonstream['mean_visible_tok_s']:.6f}/{stream['mean_visible_tok_s']:.6f}", "仅本机本模型实测"])
        w.writerow(["llama.cpp PR #34832 base", "Arc Pro B60 24GB / Ryzen 5 5600", "Muse-Glimmer 30B（PR表：Q4_K Medium 17.86 GiB；命令写UD-Q5_K_M，矛盾）", "llama-bench tg128 @ d8192", "20.81", "开放PR、未合并；非同机；口径不同；模型label有矛盾"])
        w.writerow(["llama.cpp PR #34832 head", "Arc Pro B60 24GB / Ryzen 5 5600", "同上", "llama-bench tg128 @ d8192", "21.08", "开放PR、未合并；非同机；口径不同"])
        w.writerow(["上游 Strata v0.2.10（非XeStrata）", "真实 Arc A750 8GB", "Qwen3.8 IQ3_S", "128K上下文，DFlash2解码", "12.7–14.8", "不同项目、不同模型；非XeStrata实测"])
        w.writerow(["XeStrata xe0.2.23-4", "Arc Pro B70 32GB", "Qwen4-35B-A3B MIX2 mix-m", "32K decode（官方发布说明表）", "145.2", "不同模型/GPU；官方自报；非同机"])


if __name__ == "__main__":
    figure_final_16k()
    figure_workload_landscape()
    figure_bandwidth_gap()
    figure_public_landscape()
    print("Wrote charts to", CHARTS)
