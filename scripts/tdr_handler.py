import os
import subprocess
import csv
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from pathlib import Path

from .touch_to_timeDomain import load_s1p, s1p_to_tdr, write_csv, plot_tdr

TDR_IP = "192.168.8.220"
PRESET = 3

USE_LIBREVNA    = True  # Set True to use LibreVNA instead of gRPC TDR device
LIBREVNA_SCRIPT = "TDRdir/librevna/run_librevna.py"

class TDRHandler:
    def __init__(self, path_to_tdr_file: str, tdr_data_file_folder: str, final_path: str = "tdr_run"):
        """Initialize TDRHandler with paths to TDR program and data file
        Args:
            path_to_tdr_file: Path to the TDR program executable
            tdr_data_file_folder: Path to the folder containing TDR data files
            final_path: Path to the final CSV file location where processed TDR readings will be saved
        """
        self.tdr_program_path : str = path_to_tdr_file
        self.tdr_data_path : str = tdr_data_file_folder
        self.final_path : str = final_path
        self.last_reading : float

    def process_tdr_data(self, distStart : float, distEnd : float, data_path: Path) -> bool:
        """Parse CSV file and extract reading for specified distance
        Args:
            distStart: Start picosecond timestamp
            distEnd: End picosecond timestamp
            data_path: Path to CSV data file
        Returns:
            True if matching time found and reading extracted, False otherwise
        """

        total : float = 0.0
        count : int = 0

        try:
            with open(data_path, 'r') as csvfile:
                reader = csv.reader(csvfile)
                next(reader)  # Skip header row
                for row in reader:
                    if row and distStart <= float(row[2]) <= distEnd:
                        count += 1
                        total += float(row[4])
            total = total / count if count > 0 else 0.0
            print(f"Total TDR reading between {distStart} and {distEnd} picoseconds: {total}")
            self.last_reading = total
            return True
        except Exception as e:
            print(f"Error processing TDR data: {e}")
            self.last_reading = 0.0
            return False

    def get_last_reading(self) -> float:
        """Get the last TDR reading value
        Returns:
            The last reading value
        """
        return self.last_reading
    
    def move_tdr_csv(self, new_csv: Path) -> bool:
        """Move the latest TDR CSV file into a new probe_point_# subfolder in final_path
        Args:
            new_csv: Path to the CSV file to move
        Returns:
            True if the file was moved successfully, False otherwise
        """
        try:
            base_folder = Path(self.final_path)
            base_folder.mkdir(parents=True, exist_ok=True)
            # Find the highest probe_point_# folder
            existing = [d for d in base_folder.iterdir() if d.is_dir() and d.name.startswith("probe_point_")]
            max_num = 0
            for d in existing:
                try:
                    num = int(d.name.split("probe_point_")[-1])
                    if num > max_num:
                        max_num = num
                except ValueError:
                    continue
            new_num = max_num + 1
            new_folder = base_folder / f"probe_point_{new_num}"
            new_folder.mkdir(parents=True, exist_ok=True)
            destination_path = new_folder / new_csv.name
            new_csv.rename(destination_path)
            print(f"Moved TDR CSV file to {destination_path}")
            return True
        except Exception as e:
            print(f"Failed to move TDR CSV file: {e}")
            return False
        
    def plot_impedance_file(self, csv_path, output_path, max_ohms=150):
        """
        Plot impedance profile from a CSV file and save as a PNG image.
        Args:
            csv_path: Path to the CSV file containing impedance data
            output_path: Path to save the output PNG image
            max_ohms: Maximum y-axis value for impedance (default: 1900)
        Returns:
            True if the plot was generated successfully, False otherwise
        """
        try:
            df = pd.read_csv(csv_path, comment="#")
        except Exception as exc:
            print(f"[ERROR] Failed to read {csv_path}: {exc}")
            return False

        if "Impedance_Ohms" not in df.columns:
            print(f"[SKIP] {csv_path} is missing 'Impedance_Ohms' column")
            return False

        if "Distance_mm" in df.columns:
            x = df["Distance_mm"]
            x_label = "Distance (mm)"
        else:
            x = df.index
            x_label = "Sample Index"

        y = pd.to_numeric(df["Impedance_Ohms"], errors="coerce")
        valid = y.notna()
        if not valid.any():
            print(f"[SKIP] {csv_path} has no valid impedance data")
            return False

        x = x[valid]
        y = y[valid]

        fig = Figure(figsize=(12, 6))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.plot(x, y, color="#15616d", linewidth=1.4)
        ax.set_title(f"Impedance Profile - {getattr(csv_path, 'stem', str(csv_path))}")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Impedance (Ohms)")
        ax.set_ylim(0, max_ohms)
        ax.set_xlim(0, 1950)
        ax.grid(True, linestyle="--", alpha=0.45)

        fig.tight_layout()
        fig.savefig(output_path, dpi=220)

        print(f"[OK] {csv_path} -> {output_path}")
        return True
        
    def _next_probe_folder(self) -> Path:
        """Create and return the next probe_point_N subfolder under final_path."""
        base_folder = Path(self.final_path)
        base_folder.mkdir(parents=True, exist_ok=True)
        existing = [d for d in base_folder.iterdir() if d.is_dir() and d.name.startswith("probe_point_")]
        max_num = 0
        for d in existing:
            try:
                num = int(d.name.split("probe_point_")[-1])
                if num > max_num:
                    max_num = num
            except ValueError:
                continue
        new_folder = base_folder / f"probe_point_{max_num + 1}"
        new_folder.mkdir(parents=True, exist_ok=True)
        return new_folder

    def get_fresh_reading(self, distStart: float, distEnd: float) -> float:
        """Run TDR program and get reading for specified time
        Args:
            distStart: Start picosecond timestamp
            distEnd: End picosecond timestamp
        Returns:
            TDR reading at specified time, or -1.0 if program fails or data not found
        """
        if USE_LIBREVNA:
            return self._get_fresh_reading_librevna(distStart, distEnd)
        else:
            return self._get_fresh_reading_grpc(distStart, distEnd)

    def _get_fresh_reading_librevna(self, distStart: float, distEnd: float) -> float:
        """Take a 1-port S11 measurement with the LibreVNA, convert to TDR, save outputs."""
        import datetime
        new_folder = self._next_probe_folder()
        timestamp = datetime.datetime.now().strftime("%H%M%S")
        s1p_path = new_folder / f"s11_{timestamp}.s1p"

        print("Running LibreVNA measurement...")
        result = subprocess.run(["python3", LIBREVNA_SCRIPT, str(s1p_path)])
        print(f"LibreVNA script completed with return code: {result.returncode}")

        if result.returncode != 0:
            print("LibreVNA measurement failed")
            return -1.0

        print(f"S1P saved to {s1p_path}")

        try:
            ntwk = load_s1p(str(s1p_path))
            results = s1p_to_tdr(ntwk)

            stem = s1p_path.stem
            csv_path = new_folder / f"{stem}_tdr.csv"
            png_path = new_folder / f"{stem}_tdr.png"

            write_csv(results, csv_path)
            plot_tdr(results, title=f"TDR - {stem}", output_path=png_path)
            print(f"TDR CSV -> {csv_path}")
            print(f"TDR plot -> {png_path}")

            # distStart/distEnd are in picoseconds; results["t"] is in nanoseconds
            t_start_ns = distStart / 1000.0
            t_end_ns = distEnd / 1000.0
            mask = (results["t"] >= t_start_ns) & (results["t"] <= t_end_ns)
            z_window = results["z_tdr"][mask]
            valid = np.isfinite(z_window)
            impedance = float(np.mean(z_window[valid])) if valid.any() else 0.0
            self.last_reading = impedance
            print(f"Mean impedance ({distStart}-{distEnd} ps): {impedance:.2f} Ohms")
            return impedance

        except Exception as e:
            print(f"TDR conversion failed: {e}")
            return -1.0

    def _get_fresh_reading_grpc(self, distStart: float, distEnd: float) -> float:
        """Original gRPC TDR measurement path (unchanged)."""
        print("Running TDR program...")
        result = subprocess.run(["python3", self.tdr_program_path, TDR_IP, str(PRESET)])
        print(f"TDR program completed with return code: {result.returncode}")

        # List all CSV files in the TDR data directory
        csv_files = list(Path(self.tdr_data_path).glob("*.csv"))
        if not csv_files:
            print("No CSV files found in TDR data directory")
            return -1.0
        latest_file = max(csv_files, key=os.path.getmtime)
        data_path = latest_file

        if data_path.exists():
            print(f"Processing TDR data from {data_path}")
            if not self.process_tdr_data(distStart, distEnd, data_path):
                print("Failed to process TDR data")
                return -1.0
        else:
            print("TDR data file not found")
            return -1.0

        new_folder = self._next_probe_folder()
        destination_path = new_folder / data_path.name
        try:
            data_path.rename(destination_path)
            print(f"Moved TDR CSV file to {destination_path}")
        except Exception as e:
            print(f"Failed to move TDR CSV file: {e}")
            return -1.0

        output_png = new_folder / f"{data_path.stem}_impedance.png"
        self.plot_impedance_file(destination_path, output_png)

        return self.last_reading
