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
    leg = fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.02),
                     frameon=True, fancybox=True, framealpha=1.0,
                     facecolor="white", edgecolor="#CCCCCC", **kw)
    leg.get_frame().set_linewidth(1.5)

# Error (%) among sent recommendations. x = share of cases referred (%)
x = [0, 10, 20, 30, 40, 50]
health = {"Always-Critique":   [33.67, 31.26, 30.08, 29.05, 27.00, 25.47],
          "Uncertainty-Gated": [32.47, 30.96, 30.58, 29.33, 28.11, 27.07],
          "Benefit-Gated":     [32.40, 30.74, 29.75, 29.52, 28.78, 26.53],
          "Act-or-Defer":      [32.13, 30.74, 30.33, 30.19, 29.78, 27.87],
          "SASC":              [31.13, 30.22, 28.67, 28.29, 27.78, 26.27]}
housing = {"Always-Critique":   [14.80, 12.44, 9.50, 6.67, 4.89, 4.27],
           "Uncertainty-Gated": [16.67, 14.67, 14.00, 10.86, 9.33, 6.40],
           "Benefit-Gated":     [16.67, 13.78, 13.17, 10.10, 8.44, 6.13],
           "Act-or-Defer":      [19.87, 17.78, 15.50, 11.62, 9.11, 5.87],
           "SASC":              [17.33, 14.81, 11.33, 8.57, 6.00, 4.27]}
look = {"Always-Critique": ("#54A24B", "D", "--"), "Uncertainty-Gated": ("#F58518", "s", "--"),
        "Benefit-Gated": ("#B279A2", "^", "-."), "Act-or-Defer": ("#888888", "v", ":"),
        "SASC": ("#4C78A8", "o", "-")}

def panel(ax, data, title, ylim):
    for name, v in data.items():
        c, m, ls = look[name]
        ax.plot(x, v, color=c, marker=m, ms=5, ls=ls, lw=2.0 if name == "SASC" else 1.5,
                zorder=4 if name == "SASC" else 3, label=name)
    ax.set_xlim(-2, 52); ax.set_ylim(*ylim)
    ax.set_xticks(x)
    ax.set_xlabel("Cases referred (%)")
    style(ax, title)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 3.3), dpi=600)
panel(a1, health, "[a] Health Appeals", (25, 34.5))
panel(a2, housing, "[b] Housing Law", (3, 21))
a1.set_ylabel("Error among sent (%)")

fig.suptitle("Referral Coverage", fontsize=14, x=0.53, y=0.95)
plt.tight_layout(w_pad=0.8)
legend_bottom(fig, *a1.get_legend_handles_labels(), ncol=5, fontsize=9,
              columnspacing=0.6, handletextpad=0.3, borderpad=0.4, handlelength=1.6)
plt.savefig("F7_Coverage.png", dpi=600, bbox_inches="tight")
plt.savefig("F7_Coverage.pdf", bbox_inches="tight")
