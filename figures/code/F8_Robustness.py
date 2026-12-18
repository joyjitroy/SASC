import matplotlib.pyplot as plt
import numpy as np

# ---------- Font sizes ----------
plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,      # x axis label
    "xtick.labelsize": 11,     # numbers on the x axis
    "ytick.labelsize": 11,     # policy names
})
TITLE, PANEL, LEGEND = 14, 13, 10  # main title, [a] and [b] titles, legend

def style(ax, title):
    ax.set_title(title, fontsize=PANEL)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def legend_bottom(fig, handles, labels, **kw):
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.58, 0.02),
                     frameon=True, fancybox=True, framealpha=1.0,
                     facecolor="white", edgecolor="#CCCCCC", **kw)
    leg.get_frame().set_linewidth(1.5)

policies = ["Always-\nCritique", "Uncertainty-\nGated", "Benefit-\nGated", "Act-or-\nDefer", "SASC"]
y = np.arange(len(policies))

# Error (%) over 1,000 random batch orders: mean, low, high (middle 95%). Last value: main test
health  = np.array([[29.90, 29.33, 30.42, 30.08], [30.35, 29.75, 30.92, 30.58],
                    [29.85, 29.25, 30.42, 29.75], [30.36, 29.83, 30.92, 30.33],
                    [28.82, 28.17, 29.42, 28.67]])
housing = np.array([[9.40, 8.67, 10.17, 9.50], [12.35, 11.33, 13.33, 14.00],
                    [11.85, 10.83, 12.83, 13.17], [15.01, 14.33, 15.67, 15.50],
                    [11.66, 10.83, 12.50, 11.33]])

def panel(ax, data, title, xlim, ticks):
    mean, low, high, main = data.T
    for rows, color, name in [(y[:-1], "#888888", "Other policies, mean"), (y[-1:], "#4C78A8", "SASC, mean")]:
        ax.errorbar(mean[rows], rows, xerr=[(mean - low)[rows], (high - mean)[rows]],
                    fmt="o", ms=7, color=color, lw=1.8, capsize=3, zorder=3, label=name)
    ax.scatter(main, y - 0.27, marker="v", s=38, color="#E45756", zorder=4, label="Main test")
    ax.axvline(mean[-1], color="#4C78A8", ls=":", lw=1.3, zorder=2)
    ax.set_xlim(*xlim); ax.set_ylim(4.5, -0.6)
    ax.set_xticks(ticks)
    ax.set_yticks(y); ax.set_yticklabels(policies)
    ax.set_xlabel("Error among sent (%)")
    style(ax, title)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.5), dpi=600, sharey=True)
panel(a1, health, "[a] Health Appeals", (27.8, 31.3), [28, 29, 30, 31])
panel(a2, housing, "[b] Housing Law", (8, 16.5), [8, 10, 12, 14, 16])

fig.suptitle("Robustness to Batch Order", fontsize=TITLE, x=0.58, y=0.95)
plt.tight_layout(w_pad=0.8)
h, l = a1.get_legend_handles_labels()
order = [l.index(n) for n in ("SASC, mean", "Other policies, mean", "Main test")]
legend_bottom(fig, [h[i] for i in order], [l[i] for i in order], ncol=3, fontsize=LEGEND,
              columnspacing=1.0, handletextpad=0.4, borderpad=0.4)
plt.savefig("F8_Robustness.png", dpi=600, bbox_inches="tight")
plt.savefig("F8_Robustness.pdf", bbox_inches="tight")
