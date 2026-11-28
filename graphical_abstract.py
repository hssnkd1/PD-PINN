"""Draw the graphical abstract as an editable vector PDF and a 300-DPI TIFF."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", type=Path, default=Path("MethodsX_PD_PINN_Graphical_Abstract"))
    args = parser.parse_args()
    args.stem.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(8.30, 3.45))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    dark, blue, teal = "#212936", "#284c68", "#136c65"

    def box(x, y, w, h, title, lines, fill, accent):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.014",
            facecolor=fill, edgecolor=accent, linewidth=0.9,
        ))
        ax.text(x+w/2, y+h-0.075, title, ha="center", va="center",
                fontsize=10.4, fontweight="bold", color=accent)
        for j, label in enumerate(lines):
            ax.text(x+w/2, y+h-0.16-0.065*j, label, ha="center", va="center",
                    fontsize=9, color=dark)

    def arrow(x0, y0, x1, y1, arrow_color=blue, connection="arc3"):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), connectionstyle=connection,
            arrowstyle="-|>", mutation_scale=12, linewidth=1.2, color=arrow_color,
            shrinkA=0, shrinkB=0,
        ))

    ax.text(0.047, 0.90, "Polar gradient matching for periodic incompressible flow",
            fontsize=17, color=dark, fontweight="bold", va="center")
    box(0.047, 0.38, 0.245, 0.365, "Prescribed inputs",
        ("Periodic space and time", "Initial velocity and gradient", "Viscosity and body force"),
        "#eef3f7", blue)
    box(0.377, 0.47, 0.245, 0.273, "Physics-informed network",
        ("Predict velocity and pressure", "Momentum and continuity"), "#eef3f7", blue)
    box(0.377, 0.095, 0.245, 0.275, "Initial gradient matching",
        ("Bound the velocity gradient", "Match rotation and stretch"), "#e8f4f1", teal)
    box(0.707, 0.38, 0.245, 0.365, "Independent validation",
        ("Three matched PINN variants", "Velocity and pressure errors", "Residuals and training cost"),
        "#eef3f7", blue)
    arrow(0.307, 0.605, 0.360, 0.605)
    arrow(0.638, 0.605, 0.692, 0.605)
    arrow(0.500, 0.454, 0.500, 0.387, teal)
    arrow(0.557, 0.387, 0.557, 0.454, teal)

    fig.savefig(args.stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(args.stem.with_suffix(".tiff"), dpi=300, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
