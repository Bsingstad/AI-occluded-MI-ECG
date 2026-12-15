import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ecg_path = "../../../data/ahus_ecg/dataset_JR/"


job_id = "20230513-040909.966534"

# --- Signal settings (check these against your dataset) ---
FS = 500            # sampling frequency in Hz
UNIT_TO_MV = 0.00488  # factor to convert raw values to mV (GE MUSE: 4.88 uV per LSB; 0.001 if data is in uV, 1.0 if already mV)
# Per-FS override of UNIT_TO_MV. Fill in the 1000 Hz value from the source metadata
# (e.g. AmplitudeUnitsPerBit in the MUSE XML) once confirmed; until then both use UNIT_TO_MV.
UNIT_TO_MV_BY_FS = {500: UNIT_TO_MV, 1000: UNIT_TO_MV}
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6"]  # column order in the csv

# --- Paper settings ---
PAPER_SPEED = 25    # mm/s
GAIN = 10           # mm/mV
ROW_HEIGHT = 3.0    # mV of vertical space per row (3 mV = 30 mm)
FULL_ROW_HEIGHT = 2.5  # mV per row in the 12-lead full-length plot (12 rows x 25 mm)
CALIB_SPACE = 0.4   # s of space at the start of each row for the 1 mV calibration pulse
MARGIN = 10         # mm of white margin around the paper
LAYOUT = [["I", "aVR", "V1", "V4"],
          ["II", "aVL", "V2", "V5"],
          ["III", "aVF", "V3", "V6"]]
RHYTHM_LEAD = "II"

MINOR_COLOR = "#f5c6c6"
MAJOR_COLOR = "#e07a7a"
PAPER_COLOR = "#fff7f5"


TRACE = dict(color="black", linewidth=0.7)


def make_paper(duration, n_rows, row_height):
    # Physical size of the paper area in mm, so the figure is true scale when printed at 100 %
    width_mm = (duration + CALIB_SPACE) * PAPER_SPEED
    height_mm = n_rows * row_height * GAIN
    fig_w_mm = width_mm + 2 * MARGIN
    fig_h_mm = height_mm + 2 * MARGIN
    fig = plt.figure(figsize=(fig_w_mm / 25.4, fig_h_mm / 25.4))
    ax = fig.add_axes([MARGIN / fig_w_mm, MARGIN / fig_h_mm,
                       width_mm / fig_w_mm, height_mm / fig_h_mm])

    # Axes are in seconds and mV; the figure size above fixes 25 mm/s and 10 mm/mV
    ax.set_xlim(-CALIB_SPACE, duration)
    ax.set_ylim(0, n_rows * row_height)

    # ECG grid: small boxes 1 mm (0.04 s, 0.1 mV), large boxes 5 mm (0.2 s, 0.5 mV)
    ax.set_xticks(np.arange(-CALIB_SPACE, duration + 1e-9, 0.2))
    ax.set_xticks(np.arange(-CALIB_SPACE, duration + 1e-9, 0.04), minor=True)
    ax.set_yticks(np.arange(0, n_rows * row_height + 1e-9, 0.5))
    ax.set_yticks(np.arange(0, n_rows * row_height + 1e-9, 0.1), minor=True)
    ax.grid(which="minor", color=MINOR_COLOR, linewidth=0.4)
    ax.grid(which="major", color=MAJOR_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    ax.set_facecolor(PAPER_COLOR)
    for spine in ax.spines.values():
        spine.set_color(MAJOR_COLOR)
    return fig, ax, (fig_w_mm, fig_h_mm, height_mm)


def calibration_pulse(ax, y0):
    x = np.array([-0.35, -0.3, -0.3, -0.1, -0.1, -0.05])
    y = np.array([0, 0, 1, 1, 0, 0]) + y0
    ax.plot(x, y, **TRACE)


def add_labels(fig, fs, title, sizes):
    fig_w_mm, fig_h_mm, height_mm = sizes
    fig.text(MARGIN / fig_w_mm, (MARGIN + height_mm + 2) / fig_h_mm, title, fontsize=9)
    fig.text(MARGIN / fig_w_mm, 3 / fig_h_mm,
             f"{PAPER_SPEED} mm/s   {GAIN} mm/mV   {fs} Hz", fontsize=8)


def plot_ecg_paper(signals, fs, title="", max_duration=10.0):
    duration = min(max_duration, signals.shape[0] / fs)
    col_len = duration / len(LAYOUT[0])
    n_rows = len(LAYOUT) + 1  # 3 rows of leads + rhythm strip
    fig, ax, sizes = make_paper(duration, n_rows, ROW_HEIGHT)
    trace = TRACE

    def baseline(row):
        return (n_rows - row - 0.5) * ROW_HEIGHT

    # 3x4 layout, each column shows its own 2.5 s window
    for r, row in enumerate(LAYOUT):
        y0 = baseline(r)
        calibration_pulse(ax, y0)
        for c, lead in enumerate(row):
            i0 = int(round(c * col_len * fs))
            i1 = int(round((c + 1) * col_len * fs))
            t = np.arange(i0, i1) / fs
            ax.plot(t, signals[i0:i1, LEAD_NAMES.index(lead)] + y0, **trace)
            ax.text(c * col_len + 0.04, y0 + 0.9, lead, fontsize=9, fontweight="bold")
            if c > 0:
                ax.plot([c * col_len] * 2, [y0 - 0.3, y0 + 0.3], **trace)

    # Rhythm strip
    y0 = baseline(n_rows - 1)
    calibration_pulse(ax, y0)
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    ax.plot(t, signals[:n, LEAD_NAMES.index(RHYTHM_LEAD)] + y0, **trace)
    ax.text(0.04, y0 + 0.9, RHYTHM_LEAD, fontsize=9, fontweight="bold")

    add_labels(fig, fs, title, sizes)
    return fig


def plot_ecg_full(signals, fs, title="", max_duration=10.0, row_height=FULL_ROW_HEIGHT):
    # One row per lead, each showing the whole recording
    duration = min(max_duration, signals.shape[0] / fs)
    n_rows = len(LEAD_NAMES)
    fig, ax, sizes = make_paper(duration, n_rows, row_height)

    n = int(round(duration * fs))
    t = np.arange(n) / fs
    for r, lead in enumerate(LEAD_NAMES):
        y0 = (n_rows - r - 0.5) * row_height
        calibration_pulse(ax, y0)
        ax.plot(t, signals[:n, r] + y0, **TRACE)
        ax.text(0.04, y0 + 0.6 * row_height / 2, lead, fontsize=9, fontweight="bold")

    add_labels(fig, fs, title, sizes)
    return fig


ecg = np.loadtxt(ecg_path + job_id + ".csv",delimiter=',')


ecg_reshape = np.reshape(ecg, (-1, 12), order="A")
print(ecg_reshape.shape)

# 10 s recordings: 10000 samples per lead means 1000 Hz, otherwise 500 Hz
FS = 1000 if ecg_reshape.shape[0] == 10000 else 500
print(f"FS = {FS} Hz")

signals = ecg_reshape * UNIT_TO_MV_BY_FS[FS]
signals = signals - np.median(signals, axis=0)  # center each lead on its row

# Amplitude sanity check: robust peak-to-peak (1st-99th percentile) per lead in mV.
# Compare 500 Hz and 1000 Hz files from the same patients; a constant ratio
# (e.g. ~2x) points to a different scale factor rather than real differences.
p2p = np.percentile(signals, 99, axis=0) - np.percentile(signals, 1, axis=0)
print("p2p mV:", dict(zip(LEAD_NAMES, np.round(p2p, 2))))



out_name = "./plot_ecgs/" + "Not identified on first ECG/patient_7/"+ f"example_" + str(ecg_reshape.shape[0]) + "_" + job_id
os.makedirs(os.path.dirname(out_name), exist_ok=True)

# 1) Standard 3x4 layout + rhythm strip
fig = plot_ecg_paper(signals, FS, title=" ")
fig.savefig(out_name + ".png", dpi=300)
#fig.savefig(out_name + ".pdf")  # vector version, true scale when printed at 100 %

# 2) All 12 leads, full 10 s each
fig_full = plot_ecg_full(signals, FS, title=" ")
fig_full.savefig(out_name + "_full.png", dpi=300)
#fig_full.savefig(out_name + "_full.pdf")

plt.show()
