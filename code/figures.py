"""All data figures for the paper, drawn only from results/*.json (and the simulator for the frame panel).
NeurIPS text width = 5.5in. Typeface = TeX Gyre Termes (Times), matching the paper body."""
import json, glob, os, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from wm import dataset, simulate, render, make_colors, R

for f in glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyretermes-*.otf"): fm.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": "TeX Gyre Termes", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35, "axes.axisbelow": True,
    "savefig.dpi": 300, "pdf.fonttype": 3, "legend.frameon": False})
W = 5.5
BLUE, RED, GREY, LBLUE = "#2f5d8c", "#b5443b", "#6b6b6b", "#8fb3d9"
OUT = ".."
seeds = sorted(int(re.search(r"clean_s(\d+)\.json", f).group(1)) for f in glob.glob("results/clean_s*.json"))
Rs = {m: [json.load(open(f"results/{m}_s{s}.json")) for s in seeds] for m in ["clean", "confounded"]}
def ms(a): a = np.asarray(a, float); return a.mean(0), a.std(0, ddof=1)
def label(ax, t): ax.set_title(t, loc="left", fontweight="bold", pad=4)

# --- Figure: environment frames
def fig_frames():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(2, 7, figsize=(W, 1.75), gridspec_kw={"wspace": 0.06, "hspace": 0.35})
    gs = np.linspace(6, 14, 7)
    for row, mode in enumerate(["confounded", "clean"]):
        col, _ = make_colors(gs, mode, rng)
        th = np.full((7, 1), 0.7)
        img = render(th, col)[:, 0]
        for j in range(7):
            ax = axes[row, j]; ax.imshow(np.transpose(img[j], (1, 2, 0)), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color(GREY)
            if row == 0: ax.set_title(f"$g={gs[j]:.1f}$", fontsize=7, pad=2)
        axes[row, 0].set_ylabel("confounded\ntraining" if mode == "confounded" else "causal\ntraining", fontsize=7, rotation=0, ha="right", va="center", labelpad=4)
    fig.savefig(f"{OUT}/fig_frames.pdf", bbox_inches="tight"); plt.close(fig)

# --- Figure: main behavioral/interp results
def fig_main():
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.75), gridspec_kw={"wspace": 0.55})
    splits = [("val_matched", "val."), ("decorrelated", "decorr."), ("ood_gravity", "OOD $g$")]
    x = np.arange(3); w = 0.36
    for i, (m, c, lab) in enumerate([("clean", BLUE, "causal data"), ("confounded", RED, "confounded data")]):
        mu, sd = ms([[r[s]["angle_err_hH"] for s, _ in splits] for r in Rs[m]])
        ax[0].bar(x + (i-0.5)*w, mu, w, yerr=sd, color=c, label=lab, error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax[0].set_xticks(x, [l for _, l in splits]); ax[0].set_ylabel("angle error at $t{+}H$ (rad)")
    ax[0].legend(loc="upper left", handlelength=1, borderaxespad=0); ax[0].set_ylim(0, 0.62); label(ax[0], "(a) behavior (L0)")
    for i, (m, c) in enumerate([("clean", BLUE), ("confounded", RED)]):
        mu, sd = ms([r["intervention"]["mean_abs_angle_shift_hH"] for r in Rs[m]])
        ax[1].bar(i, mu, 0.6, yerr=sd, color=c, error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax[1].set_xticks([0, 1], ["causal", "confounded"]); ax[1].set_ylabel("prediction shift (rad)"); label(ax[1], "(b) do(color) (L2)")
    for i, (m, c) in enumerate([("clean", BLUE), ("confounded", RED)]):
        for j, sp in enumerate(["val_matched", "decorrelated"]):
            mu, sd = ms([r["probe_r2"]["gravity"][sp] for r in Rs[m]])
            ax[2].bar(i + (j-0.5)*0.36, mu, 0.36, yerr=sd, color=c, alpha=1 if j == 0 else 0.4, hatch=None if j == 0 else "////",
                      edgecolor="white" if j == 0 else c, linewidth=0.0 if j == 0 else 0.5, error_kw={"elinewidth": 0.7, "capsize": 1.5})
    ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xticks([0, 1], ["causal", "confounded"]); ax[2].set_ylabel("gravity probe $R^2$")
    from matplotlib.patches import Patch
    ax[2].legend([Patch(facecolor=GREY), Patch(facecolor=GREY, alpha=0.4, hatch="////", edgecolor=GREY, linewidth=0)],
                 ["validation", "decorrelated"], loc="lower left", fontsize=6.2, handlelength=1.2)
    ax[2].set_ylim(-1.15, 1.2); label(ax[2], "(c) probe (L1)")
    fig.savefig(f"{OUT}/fig_main.pdf", bbox_inches="tight"); plt.close(fig)

# --- Figure: planner optimism (Prop. 3)
def fig_planner():
    P = json.load(open("results/planner.json")); N = P["N"]; S = list(P["seeds"])
    fig, ax = plt.subplots(1, 3, figsize=(W, 1.8), gridspec_kw={"wspace": 0.62})
    get = lambda m, k: ms([[P["seeds"][s][m][str(n)][k] for n in N] for s in S])
    for m, c, lab in [("clean", BLUE, "causal"), ("confounded", RED, "confounded")]:
        mu, sd = get(m, "realized"); ax[0].plot(N, mu, "-o", color=c, ms=2.5, lw=1, label=f"realized ({lab})"); ax[0].fill_between(N, mu-sd, mu+sd, color=c, alpha=0.15, lw=0)
        mu, sd = get(m, "predicted"); ax[0].plot(N, mu, "--", color=c, lw=0.9, label=f"predicted ({lab})")
    mu, _ = get("clean", "oracle_best"); ax[0].plot(N, mu, ":", color="k", lw=1, label="best achievable")
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("candidates compared $N$"); ax[0].set_ylabel("cost $|\\theta_{t+H}|$ (rad)")
    from matplotlib.ticker import FixedLocator, NullLocator
    ax[0].yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3])); ax[0].yaxis.set_minor_locator(NullLocator())
    ax[0].set_yticklabels(["0.01", "0.03", "0.1", "0.3"])
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, lw=1.2), Line2D([], [], color=RED, lw=1.2), Line2D([], [], color=GREY, lw=1, ls="-"),
          Line2D([], [], color=GREY, lw=1, ls="--"), Line2D([], [], color="k", lw=1, ls=":")]
    fig.legend(hs, ["causal", "confounded", "realized", "predicted", "best achievable"], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.1), handlelength=1.8, columnspacing=1.2)
    label(ax[0], "(a) predicted vs. realized")
    for m, c, lab in [("clean", BLUE, "causal"), ("confounded", RED, "confounded")]:
        mu, sd = get(m, "optimism"); ax[1].plot(N, mu, "-o", color=c, ms=2.5, lw=1, label=lab); ax[1].fill_between(N, mu-sd, mu+sd, color=c, alpha=0.15, lw=0)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xscale("log", base=2); ax[1].set_xlabel("candidates compared $N$"); ax[1].set_ylabel("realized $-$ predicted (rad)")
    label(ax[1], "(b) optimism")
    G = P["gaussian_check"]; n = np.array(sorted(int(k) for k in G))
    ax[2].plot(n, [G[str(k)]["exact_E_max"] for k in n], "-", color="k", lw=1, label="closed form")
    ax[2].plot(n, [G[str(k)]["monte_carlo"] for k in n], "o", color=RED, ms=3, mfc="none", mew=0.8, label="Monte Carlo")
    ax[2].set_xscale("log", base=2); ax[2].set_xlabel("candidates compared $N$"); ax[2].set_ylabel("optimism ($\\sigma$ units)")
    ax[2].legend(loc="lower right", handlelength=1.4); label(ax[2], "(c) theory check")
    fig.savefig(f"{OUT}/fig_planner.pdf", bbox_inches="tight"); plt.close(fig)

# --- Figure: monitors
def fig_monitor():
    scs = [("pixel_knn", "pixel $k$NN"), ("latent_mahalanobis", "latent Mahalanobis"), ("probe_physics_range", "probe: $g$ range"),
           ("kinematic_consistency", "probe: kinematic"), ("lagged_1step_residual", "lagged residual$^\\dagger$")]
    groups = [("clean", "ood_gravity", "causal / OOD $g$", BLUE), ("clean", "ood_damping", "causal / OOD damping", LBLUE),
              ("confounded", "decorrelated", "confounded / decorr.", RED)]
    fig, ax = plt.subplots(figsize=(W*0.62, 1.75)); y = np.arange(len(scs))[::-1]; h = 0.26
    for j, (m, sh, lab, c) in enumerate(groups):
        mu, sd = ms([[r["monitor"][sh][k]["auroc_shift"] for k, _ in scs] for r in Rs[m]])
        ax.barh(y - (j-1)*h, mu, h, xerr=sd, color=c, label=lab, error_kw={"elinewidth": 0.6, "capsize": 1.2})
    ax.axvline(0.5, color="k", ls="--", lw=0.6); ax.set_xlim(0.35, 0.8); ax.set_yticks(y, [l for _, l in scs])
    ax.set_xlabel("AUROC (shifted vs. training distribution)"); ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=6.2, handlelength=1)
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{OUT}/fig_monitor.pdf", bbox_inches="tight"); plt.close(fig)


# --- Figure: paired color patching (where the shortcut lives)
def fig_localize():
    L = json.load(open("results/localize.json")); K = L["ks"]; S = [k for k in L["runs"] if k.startswith("confounded")]
    fig, ax = plt.subplots(1, 2, figsize=(W, 1.85), gridspec_kw={"wspace": 0.42})
    for key, c, lab, mk in [("pca", RED, "top-$k$ PCs of $\\Delta z$ (held out)", "o"), ("rand", GREY, "random $k$-dim subspace", "s")]:
        e = np.array([[L["runs"][s][key][str(k)]["effect_fraction"] for k in K] for s in S])
        n = np.array([[L["runs"][s][key][str(k)]["norm_fraction"] for k in K] for s in S])
        ax[0].plot(K, e.mean(0), "-"+mk, color=c, ms=3, lw=1, label=lab); ax[0].fill_between(K, e.min(0), e.max(0), color=c, alpha=0.15, lw=0)
        ax[1].scatter(n.flatten(), e.flatten(), s=9, color=c, alpha=0.7, label=lab.split(" (")[0], edgecolor="none")
    pe = [L["runs"][s]["probe"]["effect_fraction"] for s in S]; pn = [L["runs"][s]["probe"]["norm_fraction"] for s in S]
    ax[0].scatter([1]*len(pe), pe, marker="*", s=40, color=BLUE, zorder=5, label="color-probe direction")
    ax[1].scatter(pn, pe, marker="*", s=45, color=BLUE, zorder=5, label="color-probe direction")
    ax[1].plot([0, 1], [0, 1], ":", color="k", lw=0.7)
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(K, [str(k) for k in K]); ax[0].set_ylim(-0.05, 1.15)
    ax[0].set_xlabel("patched subspace dimension $k$"); ax[0].set_ylabel("fraction of color effect")
    ax[1].set_xlabel("fraction of $\\|\\Delta z\\|$ patched"); ax[1].set_ylabel("fraction of color effect"); ax[1].set_xlim(-0.02, 1.02); ax[1].set_ylim(-0.05, 1.15)
    h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize=6.8)
    label(ax[0], "(a) effect vs. subspace rank"); label(ax[1], "(b) effect vs. patched norm")
    fig.savefig(f"{OUT}/fig_localize.pdf", bbox_inches="tight"); plt.close(fig)


# --- Figure 1 tiles: actual model inputs for the teaser (confounded: color tracks g; deployment: color independent)
def fig_teaser_tiles():
    gs = np.array([6.0, 8.7, 11.3, 14.0]); base, _ = make_colors(gs, "confounded", np.random.default_rng(7))
    for name, col in [("train", base), ("deploy", base[::-1])]:   # deploy: same gravities, colors reversed
        img = render(np.full((4, 1), 0.7), col)[:, 0]
        fig, axs = plt.subplots(1, 4, figsize=(1.9, 0.52), gridspec_kw={"wspace": 0.08})
        for j, ax in enumerate(axs):
            ax.imshow(np.clip(np.transpose(img[j], (1, 2, 0)) * 1.25, 0, 1), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color(GREY)
            ax.set_title(f"$g\\!=\\!{gs[j]:.0f}$", fontsize=5.5, pad=1.5)
        fig.savefig(f"{OUT}/fig1_tiles_{name}.pdf", bbox_inches="tight", pad_inches=0.01); plt.close(fig)


# --- Figure: block-tower stability (cognitive-science paradigm; original rendering, exact static physics)
def tower_stability(xs, w=1.0):
    """xs: left edges bottom->top, unit blocks. Returns (stable, first failing level, COM of upper stack at that level)."""
    xs = np.asarray(xs, float)
    for i in range(len(xs) - 1):
        com = (xs[i+1:] + w/2).mean()                       # centre of mass of all blocks above block i
        if not (xs[i] <= com <= xs[i] + w): return False, i, com
    return True, None, None

def fig_towers():
    from matplotlib.patches import Rectangle, FancyBboxPatch
    towers = [("A", [0, 0.05, -0.04, 0.03, -0.02, 0.04]),          # tall, aligned
              ("B", [0, 0.45, 0.92]),                               # short, staircase overhang
              ("C", [0, 0.22, 0.45, 0.68, 0.9, 1.1]),               # tall, drifting
              ("D", [0, 0.12])]                                     # short, aligned
    heuristic = lambda xs: len(xs) <= 4                             # illustrative cue: "short towers stand"
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.35), gridspec_kw={"wspace": 0.05})
    for ax, (name, xs) in zip(axs, towers):
        stable, lvl, com = tower_stability(xs); h_ok = heuristic(xs); diag = h_ok != stable
        if diag: ax.add_patch(FancyBboxPatch((-1.15, -2.2), 4.3, 9.95, boxstyle="round,pad=0.02,rounding_size=0.15",
                                             facecolor="#f6ecd9", edgecolor="#c9a227", linewidth=0.8, zorder=0))
        ax.plot([-1.0, 3.0], [0, 0], color="k", lw=1.2, zorder=1)
        for k, x in enumerate(xs):
            fail = (not stable) and k > lvl
            ax.add_patch(Rectangle((x, k), 1, 1, facecolor=("#e9b7b2" if fail else "#c9d7e8"), edgecolor="#333333", lw=0.8, zorder=2))
        if not stable:
            top = len(xs); ax.plot([com, com], [lvl + 1, top + 0.15], ls="--", color=RED, lw=0.9, zorder=3)
            ax.plot(com, top + 0.15, marker="v", color=RED, ms=3.5, zorder=3)
            edge = xs[lvl] + (1 if com > xs[lvl] + 1 else 0)
            ax.plot(edge, lvl + 1, marker="o", color=RED, ms=3.2, zorder=4)
        ax.set_xlim(-1.2, 3.2); ax.set_ylim(-2.3, 7.85); ax.set_aspect("equal"); ax.axis("off")
        ax.text(1.0, 7.25, f"tower {name}", ha="center", fontsize=7.5, fontweight="bold")
        for row, (lab, ok) in enumerate([("height cue", h_ok), ("physics", stable)]):
            y = -0.95 - 0.8*row
            ax.text(-0.95, y, lab + ":", fontsize=6.4, ha="left", va="center", color=GREY)
            ax.text(1.55, y, "stands" if ok else "falls", fontsize=6.6, ha="left", va="center",
                    color=(BLUE if ok else RED), fontweight="bold" if lab == "physics" else "normal")
        if diag: ax.text(1.0, 6.55, "diagnostic", ha="center", fontsize=6.4, color="#8a6d12", style="italic")
    fig.savefig(f"{OUT}/fig_towers.pdf", bbox_inches="tight"); plt.close(fig)
    return {n: tower_stability(x)[0] for n, x in towers}


# --- Figure: model inputs (a) and one illustrative rollout under reversed color (b), from saved checkpoints (seed 0)
def fig_inputs():
    import torch
    from matplotlib.gridspec import GridSpec
    from wm import WorldModel, windows, simulate, K_IN, H
    show = lambda ax, img: (ax.imshow(np.clip(np.transpose(img, (1, 2, 0)) * 1.25, 0, 1), interpolation="nearest"),
                            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False),
                            [sp.set_linewidth(0.4) or sp.set_color(GREY) for sp in ax.spines.values()])
    fig = plt.figure(figsize=(W, 4.15))
    gs = GridSpec(5, 8, figure=fig, height_ratios=[1, 1, 0.38, 1, 1.12], hspace=0.28, wspace=0.08)
    # (a) training inputs across gravity, fixed angle
    gv = np.linspace(6, 14, 8)
    for row, mode in enumerate(["confounded", "clean"]):
        col, _ = make_colors(gv, mode, np.random.default_rng(7 if mode == "confounded" else 3))
        img = render(np.full((8, 1), 0.7), col)[:, 0]
        for j in range(8):
            ax = fig.add_subplot(gs[row, j]); show(ax, img[j])
            if row == 0: ax.set_title(f"$g={gv[j]:.1f}$", fontsize=6.5, pad=2)
            if j == 0: ax.set_ylabel("confounded" if mode == "confounded" else "causal", fontsize=7, labelpad=3)
    fig.text(0.115, 0.985, "(a) training inputs: color tracks gravity only in the confounded data", fontsize=8.5, fontweight="bold", va="top")
    # (b) one deployment window with reversed color: inputs, truth, and both models' predictions
    torch.manual_seed(0); rng = np.random.default_rng(2024)
    th, om, g, b = simulate(400, (6, 14), (0.05, 0.3), rng)
    col_conf, red = make_colors(g, "confounded", rng); col = col_conf[:, [2, 1, 0]]       # reversed color, same physics
    X, Y, S = windows(render(th, col), th, om, g, b, 1 - red)
    models = {}
    for mode in ["clean", "confounded"]:
        m = WorldModel(); m.load_state_dict(torch.load(f"results/{mode}_s0.pt", weights_only=True)); m.eval(); models[mode] = m
    with torch.no_grad():
        P = {k: m.rollout(X).clamp(0, 1).numpy() for k, m in models.items()}
    from wm import centroid_angle
    err = {k: np.abs(np.angle(np.exp(1j*(centroid_angle(torch.tensor(v[:, -1])).numpy() - S[:, 5+H-1])))) for k, v in P.items()}
    i = int(np.argmax(err["confounded"] - err["clean"]))                                  # illustrative example
    steps = [1, 3, 5, 7]                                                                    # t+2, t+4, t+6, t+8
    xin = X[i].view(K_IN, 3, 32, 32).numpy()
    fig.text(0.115, 0.535, f"(b) deployment, colors reversed (true $g={S[i,2]:.1f}$): truth vs. each model's prediction",
             fontsize=8.5, fontweight="bold", va="top")
    rows = [("truth", Y[i].numpy()), ("causal", P["clean"][i]), ("shortcut", P["confounded"][i])]
    sub = GridSpec(3, 8, figure=fig, left=gs.left, right=gs.right, bottom=0.03, top=0.47, hspace=0.12, wspace=0.08)
    for r, (lab, seq) in enumerate(rows):
        for j in range(3):
            ax = fig.add_subplot(sub[r, j])
            if r == 0:
                show(ax, xin[j]); ax.set_title(["$t{-}2$", "$t{-}1$", "$t$"][j], fontsize=6.5, pad=2)
            else: ax.axis("off")
            if j == 0 and r == 0: ax.set_ylabel("input", fontsize=7, labelpad=3)
        for jj, k in enumerate(steps):
            ax = fig.add_subplot(sub[r, 4 + jj]); show(ax, seq[k])
            if r == 0: ax.set_title(f"$t{{+}}{k+1}$", fontsize=6.5, pad=2)
            if jj == 0: ax.set_ylabel(lab, fontsize=7, labelpad=3, color={"truth": "k", "causal": BLUE, "shortcut": RED}[lab])
    fig.savefig(f"{OUT}/fig_inputs.pdf", bbox_inches="tight"); plt.close(fig)
    return {"example": i, "err_causal": float(err["clean"][i]), "err_shortcut": float(err["confounded"][i]),
            "mean_err_causal": float(err["clean"].mean()), "mean_err_shortcut": float(err["confounded"].mean())}

if __name__ == "__main__":
    fig_frames(); fig_main(); fig_planner(); fig_monitor(); fig_localize(); fig_teaser_tiles(); fig_towers(); print(fig_inputs()); print("figures written")
