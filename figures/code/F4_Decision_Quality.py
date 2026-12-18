import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})

def style(ax, title):
    ax.set_title(title, fontsize=13)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def legend_bottom(fig, handles, labels, **kw):
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.02),
                     frameon=True, fancybox=True, framealpha=1.0,
                     facecolor="white", edgecolor="#CCCCCC", **kw)
    leg.get_frame().set_linewidth(1.5)

policies = ["Always-\nCritique", "Uncertainty-\nGated", "Benefit-\nGated", "Act-or-\nDefer"]
y = np.arange(len(policies))

# SASC minus policy, percentage points: difference, CI low, CI high
health  = np.array([[-1.42, -2.95, 0.14], [-1.92, -3.47, -0.46],
                    [-1.08, -2.20, 0.00], [-1.67, -3.04, -0.32]])
housing = np.array([[1.83, -0.93, 4.50], [-2.67, -5.20, -0.46],
                    [-1.83, -4.03, 0.04], [-4.17, -7.23, -1.33]])

def panel(ax, data, title):
    diff, low, high = data.T
    sig = high < 0                                  # interval excludes zero
    for mask, color, face, name in [(sig, "#4C78A8", "#4C78A8", "Excludes zero"),
                                    (~sig, "#888888", "white", "Includes zero")]:
        ax.errorbar(diff[mask], y[mask], xerr=[(diff - low)[mask], (high - diff)[mask]],
                    fmt="o", ms=7, color=color, mfc=face, mew=1.5, lw=1.8,
                    capsize=3, zorder=3, label=name)
    ax.axvline(0, color="black", lw=1.0)
    ax.plot([2, 2], [-0.4, 0.4], color="#E45756", ls="--", lw=1.8, label="2-point margin")
    ax.set_xlim(-8, 5.5); ax.set_ylim(3.6, -0.6)
    ax.set_xticks([-6, -3, 0, 3])
    ax.set_yticks(y); ax.set_yticklabels(policies)
    ax.set_xlabel("Error difference (points)")
    style(ax, title)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.9), dpi=600, sharey=True)
panel(a1, health, "(a) Health Appeals")
panel(a2, housing, "(b) Housing Law")

fig.suptitle("SASC Decision Quality", fontsize=15, y=0.95)
plt.tight_layout(w_pad=1.0)
legend_bottom(fig, *a1.get_legend_handles_labels(), ncol=3,
              columnspacing=1.2, handletextpad=0.5, borderpad=0.4)
plt.savefig("F4_Decision_Quality.png", dpi=600, bbox_inches="tight")
plt.savefig("F4_Decision_Quality.pdf", bbox_inches="tight")
