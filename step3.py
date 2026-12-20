# numpstep3.py  (nfs dossier)
# pip install torch
import time, random
import numpy as np
import torch, torch.nn as nn
from nump import GOAL, build_hstar, manhattan, astar
from numpstep2 import build_pdb, make_h

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

def encode(states):
    """(N,9) -> one-hot (N,81): position i x tuile v."""
    st = states.astype(np.int64)
    N = len(st)
    x = np.zeros((N, 81), dtype=np.float32)
    x[np.arange(N)[:, None], np.arange(9)[None, :] * 9 + st] = 1.0
    return x

def make_model(n_classes=32):
    return nn.Sequential(nn.Linear(81, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, n_classes))

@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    out = [model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()

if __name__ == "__main__":
    hstar = build_hstar()
    states = np.array(list(hstar.keys()), dtype=np.int8)
    labels = np.array(list(hstar.values()), dtype=np.int64)
    N = len(states)

    perm = np.random.permutation(N)
    tr, te = perm[: int(0.8 * N)], perm[int(0.8 * N):]
    X = torch.tensor(encode(states))
    y = torch.tensor(labels)

    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    EPOCHS, BS = 30, 512

    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        p = torch.tensor(np.random.permutation(tr))
        tot = 0.0
        for i in range(0, len(p), BS):
            b = p[i:i + BS]
            opt.zero_grad()
            loss = lossf(model(X[b]), y[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % 5 == 0 or ep == 1:
            pred = predict(model, X)
            acc = (pred[te] == labels[te]).mean()
            inad = (pred[te] > labels[te]).mean()
            print(f"epoch {ep:2d} | loss {tot/len(tr):.3f} | test acc {acc:.3f} "
                  f"| test inadm {inad:.3f}")
    print(f"entraînement: {time.time()-t0:.0f}s")

    # --- heuristique CE : table précalculée (l'inférence par état serait trop lente) ---
    pred = predict(model, X)
    pred[states.tolist().index(list(GOAL))] = 0          # h(goal) = 0
    table = {tuple(int(v) for v in s): int(p) for s, p in zip(states, pred)}
    h_ce = lambda s: table[s]

    over = np.maximum(pred - labels, 0)
    print(f"\nCE: inadm train = {(pred[tr] > labels[tr]).mean():.3f} | "
          f"inadm test = {(pred[te] > labels[te]).mean():.3f} | "
          f"surestimation moyenne (si >0) = {over[over>0].mean():.2f}")

    # --- A* sur 50 états de TEST ---
    pdb = build_pdb()
    sample = [tuple(int(v) for v in states[i]) for i in random.sample(list(te), 50)]
    configs = [("Manhattan", manhattan),
               ("PDB exacte (c=1)", make_h(pdb, 1)),
               ("PDB compressée c=8", make_h(pdb, 8)),
               ("MLP + CE", h_ce)]

    print(f"\n{'heuristique':22s} {'h moyen':>8s} {'inadm.':>8s} {'expansions':>11s} "
          f"{'non-opt.':>9s} {'écart moy.':>10s}")
    for name, h in configs:
        hv = np.array([h(tuple(int(v) for v in s)) for s in states])
        inad = (hv > labels).mean()
        exp_tot, nonopt, gap = 0, 0, 0
        for s in sample:
            cost, exp = astar(s, h)
            exp_tot += exp
            if cost > hstar[s]:
                nonopt += 1
                gap += cost - hstar[s]
        print(f"{name:22s} {hv.mean():8.2f} {inad:8.1e} {exp_tot/len(sample):11.1f} "
              f"{nonopt:6d}/50 {gap/max(nonopt,1):10.2f}")