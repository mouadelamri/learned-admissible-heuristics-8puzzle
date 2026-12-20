# numpstep5.py  (nfs dossier: nump.py, numpstep2.py, numpstep4.py)
# pip install matplotlib
import csv, time
import numpy as np
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nump import GOAL, build_hstar
from step4 import encode, make_model, model_bytes_fp16, predict, cea_logW, cea_loss, BS

SEED, EPOCHS = 0, 60

def run(kind, X, y, labels, idx, hidden=64, beta=1.0, eta=0.1, schedule=False, goal_idx=0):
    """Entraîne sur les états idx. Retourne (model, pred sur TOUS les états, β, η finaux)."""
    torch.manual_seed(SEED)
    model = make_model(hidden)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    logW = cea_logW(beta)
    idx_t = torch.as_tensor(idx)
    Xtr, ytr, ltr = X[idx_t], y[idx_t], labels[idx]
    best, stall = 1.0, 0
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            out = model(Xtr[b])
            loss = F.cross_entropy(out, ytr[b]) if kind == "CE" else cea_loss(out, ytr[b], logW, eta)
            loss.backward()
            opt.step()
        if kind == "CEA" and schedule:                      # schedule de l'Appendice J
            over = (predict(model, Xtr) > ltr).mean()
            if over < best * 0.95:
                best, stall = over, 0
            else:
                stall += 1
            if stall >= 5 and over > 0 and (beta > 0.05 or eta > 1e-3):
                beta, eta = max(beta / 2, 0.05), max(eta / 2, 1e-3)
                logW = cea_logW(beta)
                best, stall = over, 0
    pred = predict(model, X)
    pred[goal_idx] = 0
    return model, pred, beta, eta

if __name__ == "__main__":
    hstar = build_hstar()
    states = np.array(list(hstar.keys()), dtype=np.int8)
    labels = np.array(list(hstar.values()), dtype=np.int64)
    N = len(states)
    X, y = torch.tensor(encode(states)), torch.tensor(labels)
    goal_idx = int(np.where((states == np.array(GOAL, dtype=np.int8)).all(1))[0][0])
    ALL = np.arange(N)
    rows = []                                               # pour le CSV
    t_start = time.time()

    # ---------------- A) β × η (sans schedule) ----------------
    BETAS, ETAS = [1.0, 0.5, 0.2], [0.1, 0.01, 0.001]
    O = np.zeros((3, 3)); H = np.zeros((3, 3))
    _, p_ce, _, _ = run("CE", X, y, labels, ALL, goal_idx=goal_idx)
    print(f"[A] CE de référence : overestim {(p_ce > labels).mean():.2e} | h moyen {p_ce.mean():.2f}")
    for i, b in enumerate(BETAS):
        for j, e in enumerate(ETAS):
            _, p, _, _ = run("CEA", X, y, labels, ALL, beta=b, eta=e, goal_idx=goal_idx)
            O[i, j], H[i, j] = (p > labels).mean(), p.mean()
            print(f"[A] β={b:<4} η={e:<6} -> overestim {O[i,j]:.2e} | h moyen {H[i,j]:.2f}")
            rows.append(["A", f"beta={b},eta={e}", O[i, j], H[i, j]])

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, M, t in ((ax[0], np.log10(O + 1e-7), "log10(overestimation)"), (ax[1], H, "h moyen")):
        im = a.imshow(M, cmap="viridis")
        a.set_xticks(range(3)); a.set_xticklabels(ETAS); a.set_yticks(range(3)); a.set_yticklabels(BETAS)
        a.set_xlabel("η"); a.set_ylabel("β"); a.set_title(t); fig.colorbar(im, ax=a)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w")
    plt.tight_layout(); plt.savefig("ablation_beta_eta.png", dpi=150); plt.close()

    # ---------------- B) taille du modèle : CE vs CEA ----------------
    SIZES = [32, 64, 128, 256]
    res = {"CE": [], "CEA": []}
    kbs = []
    print("\n[B] taille du modèle")
    for hdn in SIZES:
        kb = model_bytes_fp16(make_model(hdn)) / 1024
        kbs.append(kb)
        for kind in ("CE", "CEA"):
            _, p, b_, e_ = run(kind, X, y, labels, ALL, hidden=hdn, schedule=True, goal_idx=goal_idx)
            res[kind].append(((p > labels).mean(), p.mean()))
            print(f"[B] hidden={hdn:3d} ({kb:6.1f} KB, compression {N/1024/kb:4.1f}x) {kind:3s} "
                  f"-> overestim {res[kind][-1][0]:.2e} | h moyen {res[kind][-1][1]:.2f}")
            rows.append(["B", f"hidden={hdn},{kind}", res[kind][-1][0], res[kind][-1][1]])
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for kind in ("CE", "CEA"):
        ax[0].plot(kbs, [max(r[0], 1e-7) for r in res[kind]], "o-", label=kind)
        ax[1].plot(kbs, [r[1] for r in res[kind]], "o-", label=kind)
    ax[1].axhline(labels.mean(), ls="--", c="gray", label="h* moyen")
    ax[0].set_yscale("log"); ax[0].set_xscale("log")
    ax[0].set_xlabel("taille modèle (KB, fp16)"); ax[1].set_xlabel("taille modèle (KB, fp16)")
    ax[0].set_ylabel("taux d'overestimation"); ax[1].set_ylabel("h moyen")
    ax[0].legend(); ax[1].legend()
    plt.tight_layout(); plt.savefig("ablation_size.png", dpi=150); plt.close()

    # ---------------- C) généralisation vs nombre d'états vus ----------------
    FR = [0.10, 0.25, 0.50, 1.00]
    rng = np.random.default_rng(SEED)
    perm_all = rng.permutation(N)
    tr_over, te_over = [], []
    print("\n[C] généralisation (CEA + schedule, hidden=64)")
    for f in FR:
        idx = np.sort(perm_all[: int(f * N)])
        mask_unseen = np.ones(N, bool); mask_unseen[idx] = False
        _, p, _, _ = run("CEA", X, y, labels, idx, schedule=True, goal_idx=goal_idx)
        o_tr = (p[idx] > labels[idx]).mean()
        o_te = (p[mask_unseen] > labels[mask_unseen]).mean() if mask_unseen.any() else float("nan")
        tr_over.append(o_tr); te_over.append(o_te)
        print(f"[C] {int(f*100):3d}% des états | overestim vus {o_tr:.2e} | non vus {o_te:.2e}")
        rows.append(["C", f"frac={f}", o_tr, o_te])
    plt.figure(figsize=(5.5, 4))
    plt.plot([f * 100 for f in FR], [max(v, 1e-7) for v in tr_over], "o-", label="états vus")
    plt.plot([f * 100 for f in FR[:-1]], [max(v, 1e-7) for v in te_over[:-1]], "s-", label="états non vus")
    plt.yscale("log"); plt.xlabel("% des états utilisés pour l'entraînement")
    plt.ylabel("taux d'overestimation"); plt.legend()
    plt.tight_layout(); plt.savefig("generalisation.png", dpi=150); plt.close()

    with open("ablations.csv", "w", newline="") as f:
        csv.writer(f).writerows([["exp", "config", "overestimation", "h_moyen_ou_non_vus"]] + rows)
    print(f"\nTerminé en {(time.time()-t_start)/60:.1f} min -> ablation_beta_eta.png, "
          f"ablation_size.png, generalisation.png, ablations.csv")