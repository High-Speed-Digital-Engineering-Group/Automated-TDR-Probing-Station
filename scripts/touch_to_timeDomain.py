"""
TDR Simulation from 1-Port S-Parameters (.s1p)
Sean Kadkhodayan | seka7178@colorado.edu | 06-03-2026

My best attempt at replicating the ADS TDR touchstone simulation with an inverse FFT
Circuit: ERF source -> R(50Ohm) -> TLD(50Ohm, 0.1ns td) -> s1p DUT(GND ref)

In: 1-port S-parameter file (.s1p), reference impedance Z0 and rise time (RT) for the ERF source
Out: Software TDR waveform (CSV) and plot (PNG)

Usage: python touch_to_timeDomain.py <path_to_s1p_file>
"""

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save-only usage; avoids Tk calls off the main thread when run under FastAPI
import matplotlib.pyplot as plt
import numpy as np
import skrf as rf
from scipy.special import erf

# ADS Simulation Params
RT_nsec = 0.16        # Rise time (ns) - ERF 10-90% rise = 2.25 × RT_nsec
Z0 = 50.0             # Source impedance (Ohms)
line_delay = 0.1e-9   # TLIND one-way delay (s) (The ads tlind block before the s1p block)
stop_time = 11e-9     # Transient stop time (s)
PAD_FACTOR = 4        # padding multiplier (higher gives finer time resolution)

# Specify output directory here
OUTPUT_DIR = Path("tdr_out/")


def load_s1p(filepath: str) -> rf.Network:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"S-parameter file not found: {filepath}")
    ntwk = rf.Network(str(path))
    if ntwk.number_of_ports != 1:
        raise ValueError(
            f"{path.name} has {ntwk.number_of_ports} ports - expected 1-port (.s1p)."
        )
    print(f"Loaded : {path.name}")
    print(f"Freq   : {ntwk.f[0]/1e9:.4f} - {ntwk.f[-1]/1e9:.4f} GHz  ({len(ntwk.f)} pts)")
    return ntwk


def s1p_to_tdr(
    ntwk: rf.Network,
    rt_ns: float = RT_nsec,
    z0: float = Z0,
    line_delay_s: float = line_delay,
    stop_s: float = stop_time,
    pad_factor: int = PAD_FACTOR,
) -> dict:

    # Compute TDR waveform from a 1-port S-parameter network.

    # Extrapolate S11 down to f==0 so the inverse FFT has a DC operating point
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ntwk_dc = ntwk.extrapolate_to_dc()

    f_dc = ntwk_dc.f
    s11 = ntwk_dc.s[:, 0, 0]
    f_max = f_dc[-1]

    # Use the gaussian to band limit the S11 data and give it a finite time domain response
    sigma_t = (rt_ns * 1e-9) / (2.0 * np.sqrt(2.0) * 0.9062)
    sigma_f = 1.0 / (2.0 * np.pi * sigma_t)
    gauss_f = np.exp(-f_dc**2 / (2.0 * sigma_f**2))
    s11_win = s11 * gauss_f

    # Set the time resolution by zero padding the S11 data
    N_orig = len(s11_win)
    N_pad = N_orig * pad_factor
    s11_pad = np.zeros(N_pad, dtype=complex)
    s11_pad[:N_orig] = s11_win

    # Inverse FFT to get the impulse response
    h_t = np.fft.irfft(s11_pad, n=2 * (N_pad - 1))
    dt = 1.0 / (2.0 * f_max * pad_factor)
    t = np.arange(len(h_t)) * dt

    # Integrate to get step response
    rho_step = np.cumsum(h_t)

    # Shift by 2 * line_delay to account for the ADS tlind block before the s1p block
    shift_n = int(round(2.0 * line_delay_s / dt))
    rho_step = np.concatenate([np.zeros(shift_n), rho_step[:-shift_n if shift_n else None]])

    # 1V normalized erf step
    inc = 0.5 * (1.0 + erf(t / (np.sqrt(2.0) * sigma_t)))

    # rho = (V_TDR - 1) / 1
    v_tdr = inc + rho_step
    rho_meas = v_tdr - 1.0

    # Z = Z0 * (1+rho) / (1-rho)
    with np.errstate(divide="ignore", invalid="ignore"):
        z_tdr = np.where(np.abs(1.0 - rho_meas) > 1e-6, z0 * (1.0 + rho_meas) / (1.0 - rho_meas), np.nan)

    keep = t <= stop_s
    return {
        "t": t[keep] * 1e9,
        "inc": inc[keep],
        "v_tdr": v_tdr[keep],
        "rho": rho_meas[keep],
        "z_tdr": z_tdr[keep],
        "dt_ps": dt * 1e12,
        "sigma_t_ps": sigma_t * 1e12,
    }


def plot_tdr(results: dict, title: str, output_path: Path) -> None:
    t = results["t"]

    fig, ax = plt.subplots(1, 1, figsize=(10, 4.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    z = results["z_tdr"]
    ax.plot(t, np.clip(z, 0, 105), color="seagreen", lw=1.5)
    ax.axhline(Z0, color="k", lw=0.7, linestyle="--", label=f"{Z0:.0f} Ohms (Z0)")
    ax.set_ylabel("Z (Ohms)")
    ax.set_xlabel("Time (ns)")
    ax.set_ylim(00, 105)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def write_csv(results: dict, output_path: Path) -> None:
    header = "t_ns,rho,z_tdr_ohm"
    data = np.column_stack(
        [
            results["t"],
            results["rho"],
            results["z_tdr"],
        ]
    )
    np.savetxt(output_path, data, delimiter=",", header=header, comments="")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a 1-port Touchstone (.s1p) file to TDR data."
    )
    parser.add_argument("s1p_file", help="Path to the .s1p file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ntwk = load_s1p(args.s1p_file)

    results = s1p_to_tdr(
        ntwk,
        rt_ns=RT_nsec,
        z0=Z0,
        line_delay_s=line_delay,
        stop_s=stop_time,
        pad_factor=PAD_FACTOR,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stem = Path(args.s1p_file).stem
    csv_path = OUTPUT_DIR / f"{stem}_tdr.csv"
    png_path = OUTPUT_DIR / f"{stem}_tdr.png"

    write_csv(results, csv_path)
    plot_tdr(results, title=f"TDR (1-port) - {stem}", output_path=png_path)

    print(f"CSV saved -> {csv_path}")
    print(f"Plot saved -> {png_path}")


if __name__ == "__main__":
    main()
