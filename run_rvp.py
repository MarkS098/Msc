"""Fit one selected E_n(L) plateau from stabilization_plot.py with Automatic-RVP.

No DVR calculations are performed. On Windows, run this file as a script.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from rvp import auto_rvp

LEVEL = 4
L_MIN = 15
L_MAX = 25
PADE_POINTS = 10


def main():
    data_dir = Path(__file__).resolve().parent / "rvp_data"
    source_file = data_dir / f"stabilization_E{LEVEL}.txt"
    if not source_file.exists():
        raise FileNotFoundError(f"Missing {source_file}; run stabilization_plot.py first.")

    full_data = np.loadtxt(source_file, ndmin=2)
    if full_data.shape[1] != 2:
        raise ValueError("Expected two columns: L and E(L).")

    data = full_data[(full_data[:, 0] >= L_MIN) & (full_data[:, 0] <= L_MAX)]
    data = data[np.argsort(data[:, 0])]
    if len(data) < max(15, PADE_POINTS):
        raise ValueError(
            f"Selected interval has only {len(data)} original points. "
            f"Automatic-RVP requires at least {max(15, PADE_POINTS)}; "
            "choose a longer interval or generate a denser L-grid."
        )

    print(f"E_{LEVEL}: {len(data)} points, L={data[0,0]:.3f}–{data[-1,0]:.3f}")
    print(f"Energy range in selected data: {data[:,1].min():.6f}–{data[:,1].max():.6f}")

    selected_name = f"selected_E{LEVEL}.txt"
    np.savetxt(data_dir / selected_name, data, fmt="%.12f")

    results_dir = data_dir / f"results_selected_E{LEVEL}"
    result_path = results_dir / "output.dat"
    if result_path.exists():
        result_path.unlink()  # Prevent stale results from being read.

    previous_dir = os.getcwd()
    try:
        os.chdir(data_dir)  # Give RVP a relative filename on Windows.
        try:
            auto_rvp(
                input_file=selected_name,
                skip_stabilization=True,
                stabilization_output_size=len(data),
                min_pade_input_size=PADE_POINTS,
                max_pade_input_size=PADE_POINTS,
                plot=False,
            )
        except ValueError as exc:
            if "0 sample(s)" not in str(exc):
                raise
            print("No Padé candidates passed RVP's clustering filter for this interval.")
            return
    finally:
        os.chdir(previous_dir)

    if not result_path.exists():
        print("RVP did not produce a resonance cluster for this interval.")
        return

    clusters = pd.read_csv(result_path, sep=r"\s+", skiprows=2)
    result = pd.DataFrame({
        "E_r": clusters["real_mean"],
        "Im(E)": clusters["imag_mean"],
        "Gamma": -2 * clusters["imag_mean"],
        "std_Er": clusters["real_std"],
        "std_ImE": clusters["imag_std"],
    })
    summary_file = data_dir / f"rvp_summary_E{LEVEL}_selected.csv"
    result.to_csv(summary_file, index=False)
    print("\nRVP clusters (not necessarily physical resonances):")
    print(result.to_string(index=False))
    print(f"\nSaved: {summary_file}")


if __name__ == "__main__":
    main()  # Required for RVP multiprocessing on Windows.