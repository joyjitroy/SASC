import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
})

def style(ax, title):
    ax.set_title(title, fontsize=13)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def legend_bottom(fig, handles, labels, **kw):
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.02),
                     frameon=True, fancybox=True, framealpha=1.0,
                     facecolor="white", edgecolor="#CCCCCC", **kw)
    leg.get_frame().set_linewidth(1.5)

policies = ["Always-\nCritique", "Uncertainty-\nGated", "Benefit-\nGated", "Act-or-\nDefer", "SASC"]
y = np.arange(len(policies))

# Case counts: sent as drafted, sent after critique, withheld after critique, withheld without critique
health  = np.array([[0, 1200, 300, 0], [1024, 176, 274, 26], [814, 386, 64, 236],
                    [1200, 0, 0, 300], [898, 302, 148, 152]])
housing = np.array([[0, 600, 150, 0], [423, 177, 48, 102], [424, 176, 49, 101],
                    [600, 0, 0, 150], [398, 202, 23, 127]])
names  = ["Sent as drafted", "Sent after critique", "Withheld after critique", "Withheld, no critique"]
colors = ["#4C78A8", "#9ECAE9", "#F58518", "#BAB0AC"]

def panel(ax, data, title):
    pct = 100 * data / data.sum(axis=1, keepdims=True)
    left = np.zeros(len(y))
    for k in range(4):
        ax.barh(y, pct[:, k], left=left, height=0.68, color=colors[k],
                edgecolor="white", lw=0.8, label=names[k], zorder=3)
        for i, v in enumerate(pct[:, k]):
            if v >= 9:
                ax.text(left[i] + v / 2, y[i], f"{v:.0f}", ha="center", va="center",
                        fontsize=10, color="white" if k == 0 else "black", zorder=4)
        left += pct[:, k]
    ax.set_xlim(0, 100); ax.set_ylim(4.5, -0.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks(y); ax.set_yticklabels(policies)
    ax.set_xlabel("Cases (%)")
    style(ax, title)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.5), dpi=600, sharey=True)
panel(a1, health, "[a] Health Appeals")
panel(a2, housing, "[b] Housing Law")

fig.suptitle("Routing by Policy", fontsize=15, x=0.58, y=0.95)
plt.tight_layout(w_pad=1.0)
legend_bottom(fig, *a1.get_legend_handles_labels(), ncol=2,
              columnspacing=1.2, handletextpad=0.5, borderpad=0.4, handlelength=1.4)
plt.savefig("F5_Routing.png", dpi=600, bbox_inches="tight")
plt.savefig("F5_Routing.pdf", bbox_inches="tight")
