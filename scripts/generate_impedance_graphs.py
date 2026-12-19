from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

BASE_DIR = Path("dataFiles/tdr_run")
CSV_DIR = BASE_DIR / "impedanceCSV"
GRAPH_DIR = BASE_DIR / "graphs"
MAX_OHMS = 1900


def plot_impedance_file(csv_path: Path, output_path: Path) -> bool:
    try:
        df = pd.read_csv(csv_path, comment="#")
    except Exception as exc:
        print(f"[ERROR] Failed to read {csv_path.name}: {exc}")
        return False

    if "Impedance_Ohms" not in df.columns:
        print(f"[SKIP] {csv_path.name} is missing 'Impedance_Ohms' column")
        return False

    if "OneWay_ps" in df.columns:
        x = df["OneWay_ps"]
        x_label = "One-Way Time (ps)"
    elif "Distance_mm" in df.columns:
        x = df["Distance_mm"]
        x_label = "Distance (mm)"
    else:
        x = df.index
        x_label = "Sample Index"

    y = pd.to_numeric(df["Impedance_Ohms"], errors="coerce")
    valid = y.notna()
    if not valid.any():
        print(f"[SKIP] {csv_path.name} has no valid impedance data")
        return False

    x = x[valid]
    y = y[valid]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, y, color="#15616d", linewidth=1.4)
    ax.set_title(f"Impedance Profile - {csv_path.stem}")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Impedance (Ohms)")
    ax.set_ylim(0, MAX_OHMS)
    ax.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    print(f"[OK] {csv_path.name} -> {output_path.name}")
    return True


def main() -> None:
    if not CSV_DIR.exists():
        print(f"[ERROR] Input directory not found: {CSV_DIR}")
        return

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(CSV_DIR.glob("*.csv"))
    if not csv_files:
        print(f"[INFO] No CSV files found in {CSV_DIR}")
        return

    total = len(csv_files)
    success = 0

    print(f"Found {total} CSV file(s) in {CSV_DIR}")
    for csv_path in csv_files:
        output_path = GRAPH_DIR / f"{csv_path.stem}_impedance.png"
        if plot_impedance_file(csv_path, output_path):
            success += 1

    print(f"Done. Generated {success}/{total} graph(s) in {GRAPH_DIR}")


if __name__ == "__main__":
    main()
