# numpstep4.py  (nfs dossier: nump.py, numpstep2.py)
import time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from nump import GOAL, build_hstar, manhattan, astar
from numpstep2 import build_pdb, make_h

SEED, HIDDEN, EPOCHS, BS, N_CLS = 0, 64, 120, 4096, 32
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ---------- données / modèle ----------
def encode(states):
    st = states.astype(np.int64)
    N = len(st)
    x = np.zeros((N, 81), dtype=np.float32)
    x[np.arange(N)[:, None], np.arange(9)[None, :] * 9 + st] = 1.0
    return x

def make_model(hidden=HIDDEN):
    return nn.Sequential(nn.Linear(81, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, N_CLS))

def model_bytes_fp16(model):
    return sum(p.numel() for p in model.parameters()) * 2

@torch.no_grad()
def predict(model, X, bs=16384):
    model.eval()
    return torch.cat([model(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)]).numpy()

# ---------- CEA loss (Éq. 5 du papier) ----------
def cea_logW(beta):
    """logW[h*, k] = log((k/h*)^beta) pour 1<=k<=h*, -inf sinon.
       h*=0 (le but) : poids 1 sur la classe 0 -> CE simple."""
    W = torch.zeros(N_CLS, N_CLS)
    W[0, 0] = 1.0
    for hs in range(1, N_CLS):
        k = torch.arange(1, hs + 1, dtype=torch.float32)
        W[hs, 1:hs + 1] = (k / hs) ** beta
    return torch.log(W)

def cea_loss(logits, y, logW, eta):
    logp = F.log_softmax(logits, dim=1)
    first = -torch.logsumexp(logp + logW[y], dim=1)      # -log Σ_{k<=h*} (k/h*)^β p_k
    ce = -logp.gather(1, y[:, None]).squeeze(1)          # -log p_{h*}
    return (first + eta * ce).mean()

# ---------- entraînement (CE ou CEA avec schedule de l'Appendice J) ----------
def train(kind, X, y, labels_np):
    torch.manual_seed(SEED)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    beta, eta = 1.0, 0.1
    logW = cea_logW(beta)
    best, stall = 1.0, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), BS):
            b = perm[i:i + BS]
            opt.zero_grad()
            out = model(X[b])
            loss = F.cross_entropy(out, y[b]) if kind == "CE" else cea_loss(out, y[b], logW, eta)
            loss.backward()
            opt.step()
        pred = predict(model, X)
        over = (pred > labels_np).mean()
        if kind == "CEA":
            if over < best * 0.95:
                best, stall = over, 0
            else:
                stall += 1
            if stall >= 5 and over > 0 and (beta > 0.05 or eta > 1e-3):
                beta, eta = max(beta / 2, 0.05), max(eta / 2, 1e-3)
                logW = cea_logW(beta)
                best, stall = over, 0
        if ep == 1 or ep % 10 == 0:
            extra = f" | β={beta:.3f} η={eta:.4f}" if kind == "CEA" else ""
            print(f"[{kind}] epoch {ep:3d} | loss {loss.item():.3f} | "
                  f"h moyen {pred.mean():.2f} | overestim {over:.2e}{extra}")
    return model

# ---------- baseline : table h* compressée (min par blocs, ordre lexicographique) ----------
def compressed_table(states, labels, c):
    order = np.lexsort(states.T[::-1])                       # tri lexicographique
    rank = {tuple(int(v) for v in states[i]): r for r, i in enumerate(order)}
    h_sorted = labels[order]
    pad = (-len(h_sorted)) % c
    padded = np.concatenate([h_sorted, np.full(pad, 127, dtype=h_sorted.dtype)])
    tab = padded.reshape(-1, c).min(axis=1)
    return (lambda s: int(tab[rank[s] // c])), len(tab)      # len(tab) octets (1 octet/entrée)

if __name__ == "__main__":
    hstar = build_hstar()
    states = np.array(list(hstar.keys()), dtype=np.int8)
    labels = np.array(list(hstar.values()), dtype=np.int64)
    N = len(states)
    X, y = torch.tensor(encode(states)), torch.tensor(labels)
    goal_idx = int(np.where((states == np.array(GOAL, dtype=np.int8)).all(1))[0][0])
    keys = [tuple(int(v) for v in s) for s in states]

    results = {}   # nom -> (fonction h, octets, vecteur h sur tous les états)
    for kind in ("CE", "CEA"):
        t0 = time.time()
        model = train(kind, X, y, labels)
        pred = predict(model, X)
        pred[goal_idx] = 0
        table = dict(zip(keys, pred.tolist()))
        results[f"MLP + {kind}"] = (table.__getitem__, model_bytes_fp16(model), pred)
        print(f"[{kind}] terminé en {time.time()-t0:.0f}s\n")

    mem = model_bytes_fp16(make_model())
    c = max(1, round(N / mem))
    h_c, nbytes = compressed_table(states, labels, c)
    results[f"Table h* compressée c={c}"] = (h_c, nbytes, np.array([h_c(k) for k in keys]))

    pdb = build_pdb()
    results["PDB 4 tuiles (étape 2)"] = (make_h(pdb, 1), len(pdb), None)
    results["Manhattan"] = (manhattan, 0, None)

    random.seed(1)
    sample = random.sample(keys, 50)
    print(f"mémoire MLP (fp16) = {mem/1024:.1f} KB | table h* complète = {N/1024:.0f} KB "
          f"| compression ≈ {N/mem:.1f}x\n")
    print(f"{'heuristique':26s} {'KB':>6s} {'h moyen':>8s} {'overestim.':>11s} "
          f"{'expansions':>11s} {'non-opt.':>9s} {'écart':>6s}")
    print(f"{'(h* moyen)':26s} {'':6s} {labels.mean():8.2f}")
    for name, (h, nb, hv) in results.items():
        if hv is None:
            hv = np.array([h(k) for k in keys])
        over = (hv > labels).mean()
        exp_tot, nonopt, gap = 0, 0, 0
        for s in sample:
            cost, exp = astar(s, h)
            exp_tot += exp
            if cost > hstar[s]:
                nonopt += 1
                gap += cost - hstar[s]
        print(f"{name:26s} {nb/1024:6.1f} {hv.mean():8.2f} {over:11.2e} "
              f"{exp_tot/len(sample):11.1f} {nonopt:6d}/50 {gap/max(nonopt,1):6.2f}")