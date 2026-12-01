"""Paired color patching: where in the latent does the color shortcut live?

For each checkpoint, encode matched windows with the original color (recipient z) and with red/blue swapped
(donor z'), with physics held fixed. Let d = z' - z. Patching z + P d for a projector P measures how much of the
color-reversal effect on the predicted angle passes through the subspace of P.

  - probe:   P projects onto the unit color-probe direction (ridge fit of redness on z, training condition data)
  - pca-k:   P projects onto the top-k principal directions of d, fit on one half of the windows (fit split)
             and evaluated on the other half (eval split), so the subspace is not tuned on the windows it is scored on
  - rand-k:  P projects onto a random k-dimensional subspace (10 draws per k): the null for "any k dims"

Effect fraction = shift(patch) / shift(full donor). Norm fraction = mean ||P d|| / mean ||d||.
Extends the paired-color pilot by collaborators (identical full-donor and probe protocol).
Writes results/localize.json."""
import json, glob, re, numpy as np, torch
from sklearn.linear_model import RidgeCV
from wm import WorldModel, dataset, K_IN, R, H, centroid_angle

torch.set_num_threads(2)
KS = [1, 2, 4, 8, 16, 32]; N_RAND = 10
wrap = lambda x: np.abs(np.angle(np.exp(1j*x)))

@torch.no_grad()
def encode(m, x): return torch.cat([m.enc(v) for v in x.split(256)])

@torch.no_grad()
def final_angle(m, z):
    out = []
    for v in z.split(256):
        for _ in range(H): v = v + m.dyn(v)
        out.append(centroid_angle(m.decode(v)))
    return torch.cat(out).numpy()

def patch_stats(m, z, d, P, y0, full):
    dd = d @ P
    return {"effect_fraction": float(wrap(final_angle(m, z + dd) - y0).mean() / full),
            "norm_fraction": float(dd.norm(dim=1).mean() / d.norm(dim=1).mean())}

seeds = sorted(int(re.search(r"clean_s(\d+)\.pt", f).group(1)) for f in glob.glob("results/clean_s*.pt"))
X, _, _ = dataset(120, "clean", 990001)                       # evaluation episodes, colour independent of physics
Xf = X.view(len(X), K_IN, 3, R, R).flip(2).reshape_as(X)       # red <-> blue: r -> 1 - r, physics unchanged
half = np.random.default_rng(0).permutation(len(X)); fit_idx, ev_idx = half[: len(X)//2], half[len(X)//2:]
out = {"ks": KS, "n_windows_eval": len(ev_idx), "runs": {}}
for s in seeds:
    for mode in ["clean", "confounded"]:
        m = WorldModel(); m.load_state_dict(torch.load(f"results/{mode}_s{s}.pt", weights_only=True)); m.eval()
        Xt, _, St = dataset(120, mode, 991000 + s + (500 if mode == "confounded" else 0))
        w = torch.tensor(RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(encode(m, Xt).numpy(), St[:, 4]).coef_, dtype=torch.float32)
        w = w / w.norm()
        z, zf = encode(m, X), encode(m, Xf); d_all = zf - z
        # PCA of the colour-induced latent change on the fit split
        U = torch.linalg.svd(d_all[fit_idx] - d_all[fit_idx].mean(0), full_matrices=False).Vh   # rows: principal directions
        z, d = z[ev_idx], d_all[ev_idx]
        y0 = final_angle(m, z); full = float(wrap(final_angle(m, z + d) - y0).mean())
        rec = {"full_shift": full, "probe": patch_stats(m, z, d, torch.outer(w, w), y0, full),
               "cos_probe_pc1": float(abs(U[0] @ w)), "pca": {}, "rand": {}}
        rng = np.random.default_rng(1000*s + (7 if mode == "confounded" else 3))
        for k in KS:
            B = U[:k].T; rec["pca"][k] = patch_stats(m, z, d, B @ B.T, y0, full)
            rs = []
            for _ in range(N_RAND):
                Q, _ = torch.linalg.qr(torch.tensor(rng.normal(size=(32, k)), dtype=torch.float32))
                rs.append(patch_stats(m, z, d, Q @ Q.T, y0, full))
            rec["rand"][k] = {key: float(np.mean([r[key] for r in rs])) for key in rs[0]}
        out["runs"][f"{mode}_s{s}"] = rec
        print(mode, s, "full %.3f" % full, "probe %.3f" % rec["probe"]["effect_fraction"],
              "pca", [round(rec["pca"][k]["effect_fraction"], 2) for k in KS],
              "rand", [round(rec["rand"][k]["effect_fraction"], 2) for k in KS], flush=True)
json.dump(out, open("results/localize.json", "w"), indent=1)
