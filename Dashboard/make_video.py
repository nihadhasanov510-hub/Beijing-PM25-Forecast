# Creates the one-year forecast animation (demo_video.mp4).
# Needed files: model.joblib, test_data.csv (in the same folder as this script).
# One-time setup: pip install imageio-ffmpeg
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Patch

try:
    import imageio_ffmpeg
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    pass   # the system ffmpeg will be used

LIMITS = [9, 35.4, 55.4, 125.4, 225.4]
NAMES = ["Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]
FPS = 1.5   # days shown per second: a smaller value makes the video slower. Duration = 364 / FPS seconds (1.5 -> about 4 minutes)
COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#8e44ad", "#7b241c"]


def color(v):
    return COLORS[sum(v > lim for lim in LIMITS)]


M = joblib.load("model.joblib")
data = pd.read_csv("test_data.csv", parse_dates=["date"])
X = data[M["feats"]]
data["mid"] = M["mid"].predict(X)
data["lo"] = np.maximum(M["lo"].predict(X) - M["shift"], 0)
data["hi"] = M["hi"].predict(X) + M["shift"]

order = data.groupby("station")["y"].mean().sort_values().index.tolist()   # most polluted station on top
daily = data.groupby("date")[["y", "mid", "lo", "hi"]].mean()
days = list(daily.index)

fig = plt.figure(figsize=(12, 7), dpi=100)
gs = fig.add_gridspec(2, 1, height_ratios=[3, 1.2], hspace=0.5)
ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
fig.subplots_adjust(left=0.13, right=0.97, top=0.86, bottom=0.12)
title = fig.text(0.5, 0.95, "Beijing PM2.5: next-day forecast vs actual", ha="center", fontsize=16, weight="bold")
banner = fig.text(0.5, 0.905, "", ha="center", fontsize=12, weight="bold")
fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, NAMES)], loc="lower center", ncol=6, frameon=False, fontsize=9)

# bottom chart (static part): 12-station average
ax2.fill_between(daily.index, daily["lo"], daily["hi"], alpha=0.2, color="#4a5568", label="80% interval")
ax2.plot(daily.index, daily["y"], color="red", lw=1.2, label="Actual")
ax2.plot(daily.index, daily["mid"], color="blue", lw=1.2, label="Forecast")
ax2.set_ylabel("PM2.5 (µg/m³)")
ax2.set_title("12-station average", fontsize=10)
ax2.legend(loc="upper left", fontsize=8, ncol=3)
ax2.spines[["top", "right"]].set_visible(False)
cursor = ax2.axvline(days[0], color="black", lw=1.5)

yy = np.arange(len(order))
writer = animation.FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-r", "25"])   # -r 25: plays smoothly in browsers
with writer.saving(fig, "demo_video.mp4", dpi=100):
    for d in days:
        t = data[data["date"] == d].set_index("station").reindex(order)   # on some days a station has no data
        ok = t["mid"].notna().to_numpy()
        t, y_ok = t[ok], yy[ok]
        ax1.clear()
        ax1.barh(y_ok, t["mid"], color=[color(v) for v in t["mid"]], height=0.6)
        ax1.errorbar(t["mid"], y_ok, xerr=[np.maximum(t["mid"] - t["lo"], 0), np.maximum(t["hi"] - t["mid"], 0)],
                     fmt="none", ecolor="#4a5568", capsize=3)
        ax1.scatter(t["y"], y_ok, marker="D", s=45, color="#222", edgecolor="white", zorder=3, label="Actual (next day)")
        ax1.set_yticks(yy)
        ax1.set_yticklabels(order)
        ax1.set_xlim(0, 560)
        ax1.set_xlabel("PM2.5 (µg/m³)")
        ax1.legend(loc="lower right", fontsize=9)
        ax1.spines[["top", "right"]].set_visible(False)
        n_bad = int((t["mid"] > 55.4).sum())
        nxt = d + pd.Timedelta(days=1)
        banner.set_text(f"Forecast for {nxt:%d %b %Y}: {n_bad}/{len(t)} stations 'Unhealthy' or worse")
        banner.set_color("#c0392b" if n_bad >= 6 else "#e67e22" if n_bad > 0 else "#27ae60")
        cursor.set_xdata([d, d])
        writer.grab_frame()
print("Done: demo_video.mp4,", len(days), "frames")
