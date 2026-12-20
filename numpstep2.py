# step2_pdb.py  (nfs dossier m3a nump.py)
import itertools, random, time
from collections import deque
import numpy as np
from nump import GOAL, neighbors, build_hstar, manhattan, astar   # mn l-étape 1

PATTERN = (0, 1, 2, 3, 4)          # blank + tuiles 1..4
ADJ = {i: [j for j in range(9)
           if abs(i // 3 - j // 3) + abs(i % 3 - j % 3) == 1] for i in range(9)}

# --- ranking lexicographique de tous les états abstraits ---
ALL = list(itertools.permutations(range(9), len(PATTERN)))   # ordre lexicographique
RANK = {a: i for i, a in enumerate(ALL)}                     # 15120 entrées

def abstract(s):
    return tuple(s.index(v) for v in PATTERN)

def abs_neighbors(a):
    b = a[0]
    for n in ADJ[b]:
        new = list(a)
        new[0] = n
        if n in a[1:]:                       # une tuile du pattern bouge vers b
            new[a.index(n)] = b
        yield tuple(new)

def build_pdb():
    start = abstract(GOAL)
    dist = np.full(len(ALL), -1, dtype=np.int16)
    dist[RANK[start]] = 0
    q = deque([start])
    while q:
        a = q.popleft()
        for n in abs_neighbors(a):
            r = RANK[n]
            if dist[r] < 0:
                dist[r] = dist[RANK[a]] + 1
                q.append(n)
    return dist

def compress(pdb, c):
    """Blocs de c entrées consécutives (ordre lexicographique) -> min."""
    pad = (-len(pdb)) % c
    padded = np.concatenate([pdb, np.full(pad, 10**4, dtype=pdb.dtype)])
    return padded.reshape(-1, c).min(axis=1)

def make_h(pdb, c=1):
    table = pdb if c == 1 else compress(pdb, c)
    return lambda s: int(table[RANK[abstract(s)] // c])

if __name__ == "__main__":
    pdb = build_pdb()
    print(f"PDB: {len(pdb)} états abstraits, h max = {pdb.max()}, "
          f"non atteints = {(pdb < 0).sum()}")

    hstar = build_hstar()
    states = list(hstar.keys())
    random.seed(0)
    sample = random.sample(states, 50)

    configs = [("Manhattan", manhattan),
               ("PDB exacte (c=1)", make_h(pdb, 1)),
               ("PDB compressée c=8", make_h(pdb, 8)),
               ("PDB compressée c=64", make_h(pdb, 64))]

    print(f"\n{'heuristique':22s} {'h moyen':>8s} {'inadm.':>8s} "
          f"{'expansions':>11s} {'temps':>7s}")
    print(f"{'(h* moyen)':22s} {np.mean(list(hstar.values())):8.2f}")
    for name, h in configs:
        hv = np.array([h(s) for s in states])
        hs = np.array([hstar[s] for s in states])
        inadm = np.mean(hv > hs)                 # taux d'inadmissibilité
        t0, exp_tot = time.time(), 0
        for s in sample:
            cost, exp = astar(s, h)
            assert cost == hstar[s]
            exp_tot += exp
        print(f"{name:22s} {hv.mean():8.2f} {inadm:8.1e} "
              f"{exp_tot/len(sample):11.1f} {time.time()-t0:6.1f}s")