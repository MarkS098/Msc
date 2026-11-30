
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Folder containing RVP results
data_dir = Path(__file__).resolve().parent / "rvp_data"

fig, ax = plt.subplots(figsize=(10, 7))

# Plot all RVP cluster results
for n in range(1, 4):

    filename = data_dir / f"rvp_summary_E{n}_selected.csv"

    if not filename.exists():
        print(f"Missing: {filename}")
        continue

    data = pd.read_csv(filename)

    ax.errorbar(
        data["E_r"],
        data["Im(E)"],
        xerr=data["std_Er"],
        yerr=data["std_ImE"],
        fmt="o",
        capsize=3,
        markersize=6,
        linestyle="none",
        label=fr"$E_{n}$"
    )

    # Label each cluster
    for j, row in data.iterrows():
        ax.annotate(
            f"E{n}.{j+1}",
            (row["E_r"], row["Im(E)"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9
        )

# Axes
ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
ax.axvline(0, color="black", linestyle="--", linewidth=0.8)

ax.set_xlabel(r"$\mathrm{Re}(E)$")
ax.set_ylabel(r"$\mathrm{Im}(E)$")
ax.set_title("RVP Resonance Clusters")

ax.legend(title="Stabilization level")
ax.grid(True, alpha=0.3)

plt.tight_layout()

# Save figure
plt.savefig(data_dir / "rvp_clusters.png", dpi=300)
plt.show()
