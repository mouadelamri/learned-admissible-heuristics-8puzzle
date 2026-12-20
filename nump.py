# step1_astar_8puzzle.py
import heapq, random, time
from collections import deque
import numpy as np

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)   # 0 = case vide

def neighbors(s):
    i = s.index(0)
    r, c = divmod(i, 3)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            j = nr * 3 + nc
            l = list(s)
            l[i], l[j] = l[j], l[i]
            yield tuple(l)

def build_hstar():
    """BFS depuis GOAL -> h*(s) pour tous les états atteignables."""
    dist = {GOAL: 0}
    q = deque([GOAL])
    while q:
        s = q.popleft()
        for n in neighbors(s):
            if n not in dist:
                dist[n] = dist[s] + 1
                q.append(n)
    return dist

def manhattan(s):
    d = 0
    for i, t in enumerate(s):
        if t:
            g = t - 1
            d += abs(i // 3 - g // 3) + abs(i % 3 - g % 3)
    return d

def zero_h(s):
    return 0

def astar(start, h):
    """A* avec reopening. Retourne (coût, nb nœuds expansés)."""
    tie = 0
    open_ = [(h(start), 0, tie, start)]
    g = {start: 0}
    expanded = 0
    while open_:
        f, gs, _, s = heapq.heappop(open_)
        if gs > g[s]:          # entrée périmée
            continue
        if s == GOAL:
            return gs, expanded
        expanded += 1
        for n in neighbors(s):
            ng = gs + 1
            if ng < g.get(n, 10**9):
                g[n] = ng
                tie += 1
                heapq.heappush(open_, (ng + h(n), ng, tie, n))
    return None

if __name__ == "__main__":
    t0 = time.time()
    hstar = build_hstar()
    print(f"États atteignables : {len(hstar)}  (attendu 181440)")
    print(f"h* max             : {max(hstar.values())}  (attendu 31)")
    print(f"BFS en {time.time()-t0:.1f}s")

    # --- sauvegarde du dataset (utilisé à l'étape 3) ---
    states = np.array(list(hstar.keys()), dtype=np.int8)       # (181440, 9)
    labels = np.array(list(hstar.values()), dtype=np.int8)     # (181440,)
    np.savez_compressed("dataset_8puzzle.npz", states=states, h=labels)

    # --- test A* : Manhattan vs h=0 ---
    random.seed(0)
    sample = random.sample(list(hstar.keys()), 50)
    for name, h in (("Manhattan", manhattan), ("h = 0 (Dijkstra)", zero_h)):
        t0 = time.time()
        exp_total = 0
        for s in sample:
            cost, exp = astar(s, h)
            assert cost == hstar[s], "coût non optimal !"
            exp_total += exp
        print(f"{name:18s}: expansions moyennes = {exp_total/len(sample):9.1f}"
              f" | temps = {time.time()-t0:.1f}s | tous optimaux ✔")