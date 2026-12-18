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
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def legend_bottom(fig, handles, labels, **kw):
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.53, 0.02),
                     frameon=True, fancybox=True, framealpha=1.0,
                     facecolor="white", edgecolor="#CCCCCC", **kw)
    leg.get_frame().set_linewidth(1.5)

# Error (%) among sent recommendations at 20% referral. x = critique limit (%)
x = np.arange(0, 101, 10)
ug_h = [30.33, 30.58, 30.67, 30.58, 30.42, 29.67, 29.75, 30.00, 30.17, 30.08, 30.08]
bg_h = [30.33, 30.33, 30.17, 29.75, 29.42, 29.42, 29.25, 28.75, 29.25, 29.92, 30.08]
sa_h = [30.33, 29.58, 29.00, 28.67, 28.58, 28.50, 28.67, 28.67, 28.67, 28.67, 28.67]
ug_l = [15.50, 13.17, 12.17, 14.00, 11.67, 10.00, 9.33, 9.33, 9.33, 9.50, 9.50]
bg_l = [15.50, 13.33, 13.33, 13.17, 11.67, 9.67, 9.17, 9.17, 9.33, 9.67, 9.50]
sa_l = [15.50, 13.33, 12.83, 11.33, 10.67, 10.50, 10.33, 10.17, 10.17, 10.17, 10.17]

def panel(ax, ug, bg, sa, title, ylim):
    ax.axvline(30, color="#999999", ls=":", lw=1.5, label="Limit in main test")
    ax.plot(x, ug, color="#F58518", marker="s", ms=4.5, lw=1.5, ls="--", label="Uncertainty-Gated")
    ax.plot(x, bg, color="#B279A2", marker="^", ms=5, lw=1.5, ls="-.", label="Benefit-Gated")
    ax.plot(x, sa, color="#4C78A8", marker="o", ms=5, lw=2.0, label="SASC")
    ax.set_xlim(-3, 103); ax.set_ylim(*ylim)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Critique limit (%)")
    style(ax, title)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.3), dpi=600)
panel(a1, ug_h, bg_h, sa_h, "[a] Health Appeals", (28, 31.2))
panel(a2, ug_l, bg_l, sa_l, "[b] Housing Law", (8, 16.5))
a1.set_ylabel("Error among sent (%)")

fig.suptitle("Critique Cost and Risk", fontsize=15, x=0.53, y=0.95)
plt.tight_layout(w_pad=1.0)
legend_bottom(fig, *a1.get_legend_handles_labels(), ncol=2,
              columnspacing=1.2, handletextpad=0.5, borderpad=0.4, handlelength=2.2)
plt.savefig("F6_Cost_Risk.png", dpi=600, bbox_inches="tight")
plt.savefig("F6_Cost_Risk.pdf", bbox_inches="tight")
