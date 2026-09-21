"""Render recorded benchmark observations into an annotated comparison figure. The plot
reads measured latency and correctness rather than synthesizing data. Media generation
is external tooling and adds no runtime dependency to the installed decision library.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Convert recorded latency and correctness statistics into a labelled figure without generating
# new observations.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    methods = ["binary", "binary_full_logits", "label", "json"]
    names = ["LLM2Jev · tail logits", "LLM2Jev · full logits", "Generate one label", "Generate JSON"]
    colors = ["#117c6f", "#729c94", "#4266a0", "#be8843"]
    fig, ax = plt.subplots(figsize=(12, 5.6), layout="constrained")
    fig.patch.set_facecolor("#f6f5f1")
    ax.set_facecolor("#f6f5f1")
    values = [report["summary"][method]["p50_ms"] for method in methods]
    bars = ax.barh(names, values, color=colors, height=0.58)
    ax.invert_yaxis()
    for bar, method in zip(bars, methods):
        row = report["summary"][method]
        quality = row["correct"] / row["runs"] * 100
        ax.text(bar.get_width() + max(values)*0.025, bar.get_y()+bar.get_height()/2,
                f'{row["p50_ms"]:.1f} ms  |  {quality:.0f}% correct', va="center", fontsize=12)
    ax.set_xlim(0, max(values)*1.46)
    ax.set_xlabel("Median end-to-end latency per record (lower is faster)", fontsize=11)
    ax.set_title(args.title + "\nApple M4 · MPS · float32 · thinking off", loc="left", fontsize=17, pad=22)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=12)
    ax.grid(axis="x", alpha=0.16)
    ax.set_axisbelow(True)
    fig.text(0.02, -0.05, "12 hand-authored records; fixed threshold 0.5. Smoke evidence, not production accuracy.\n"
             "Same loaded model; no prefix cache. JSON is prompted, not grammar-constrained. Raw observations are published.", fontsize=10, color="#475569")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
