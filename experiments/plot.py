"""Render results/curves.png and results/memory_table.md from summary.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


_LABEL = {
    "baseline": "SGD baseline",
    "multilevel": "Two-grid (this PoC)",
    "neural_ode": "Neural-ODE (dopri5)",
}
_COLOR = {
    "baseline": "tab:blue",
    "multilevel": "tab:orange",
    "neural_ode": "tab:green",
}


def plot_summary(summary_json, png_path, table_md_path):
    with open(summary_json) as f:
        s = json.load(f)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in s["results"]:
        c = r["curve"]
        ts = [pt["t"] for pt in c]
        ls = [pt["loss"] for pt in c]
        accs = [pt["acc"] for pt in c]
        name = r["name"]
        ax_loss.plot(ts, ls, label=_LABEL.get(name, name), color=_COLOR.get(name))
        ax_acc.plot(ts, accs, label=_LABEL.get(name, name), color=_COLOR.get(name))

    ax_loss.set_xlabel("wall-clock (s)")
    ax_loss.set_ylabel("test cross-entropy")
    ax_loss.set_title("Test loss vs wall-clock")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_acc.set_xlabel("wall-clock (s)")
    ax_acc.set_ylabel("test accuracy")
    ax_acc.set_title("Test accuracy vs wall-clock")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    cfg = s["config"]
    fig.suptitle(
        f"PreActResNet depth={cfg['depth']} width={cfg['width']} on "
        f"{cfg['dataset'].upper()}, budget {cfg['budget_sec']:.0f}s per trainer "
        f"(device={s['device']})",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    # memory table
    lines = [
        "| Trainer | Final acc | Wall-clock (s) | Peak GPU mem (MB) |",
        "|---|---|---|---|",
    ]
    for r in s["results"]:
        lines.append(
            f"| {_LABEL.get(r['name'], r['name'])} "
            f"| {r['final_acc']:.4f} "
            f"| {r['wall']:.1f} "
            f"| {r.get('peak_mem_mb', 0.0):.1f} |"
        )
    Path(table_md_path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys
    plot_summary(sys.argv[1], sys.argv[2], sys.argv[3])
