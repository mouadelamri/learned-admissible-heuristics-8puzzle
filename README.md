# Learning Admissible Heuristics for A\* — scaled-down reproduction (8-puzzle)

Re-implementation and benchmark of **"Learning Admissible Heuristics for A\*: Theory and Practice"**
(E. Futuhi & N. R. Sturtevant, ICLR 2026, [arXiv:2509.22626](https://arxiv.org/abs/2509.22626)),
carried out for the *Master Science des Données et Analytique (SDA)* research assignment at
Université Cadi Ayyad (Safi).

**Authors:** Aadil Zahir, Mouad Elamri — **Supervisor:** Pr. J. Bakkas

## TL;DR

Neural heuristics are accurate on average but often **overestimate** the true cost-to-go, which breaks
A\*'s optimality guarantee. The paper trains the network with a **Cross-Entropy Admissibility (CEA)** loss
that treats overestimation and underestimation asymmetrically. We reproduce the idea on the 8-puzzle,
where the whole state space (181,440 states) can be enumerated, so admissibility is measured exactly.

At equal memory (22.4 KB, ≈ 7.9× smaller than the full h\* table):

| Heuristic | Memory (KB) | Mean h | Overestimated states | A\* expansions (50 instances) | Non-optimal |
|---|---:|---:|---:|---:|---:|
| MLP + cross-entropy (CE) | 22.4 | 22.09 | 26.5 % | 249.4 | 0/50 |
| **MLP + CEA** | 22.4 | 18.63 | **0** | **149.4** | 0/50 |
| h\* table compressed (min over blocks, c = 8) | 22.1 | 18.54 | 0 | 163.4 | 0/50 |
| 4-tile pattern database | 14.8 | 18.43 | 0 | 439.2 | 0/50 |
| Manhattan distance | 0 | 14.00 | 0 | 1595.2 | 0/50 |

Mean h\* = 21.97. Overestimation is measured on **all** 181,440 states.

## What the code does

1. `nump.py` — neighbours, reverse BFS from the goal (gives h\* for every state), Manhattan distance,
   A\* with node re-opening.
2. `numpstep2.py` — exact 4-tile pattern database and block-minimum compressed versions.
3. `step3.py` — stand-alone baseline: MLP trained with plain cross-entropy (80/20 train/test split),
   used to see how often a CE-trained heuristic overestimates.
4. `step4.py` — MLP (81 → H → H → 32), CE vs CEA loss, the β/η schedule of the paper's Appendix J,
   a memory-matched compressed h\* table, and the A\* benchmark.
5. `step5.py` — three ablations: (β, η) grid, model size, fraction of states seen during training.

### The CEA loss

For a state with true cost h\* and predicted class distribution p:

```
L_CEA = −log( Σ_{k=1..h*} (k / h*)^β · p_k )  +  η · ( −log p_{h*} )
```

Probability mass on classes k > h\* (overestimation) never enters the first term, so it is penalised.
Small β favours admissibility; large β favours a stronger heuristic. Training starts at β = 1, η = 0.1 and
both are halved (floors 0.05 and 10⁻³) when the overestimation rate stalls for 5 epochs.

## Ablations

| Experiment | Main observation |
|---|---|
| (β, η) grid, 9 configs | All 9 beat CE (26.4 %); best (β = 0.2, η = 10⁻³) reaches 3.1×10⁻⁴ (≈ 840× lower) with mean h 18.17 |
| Model size 9–186 KB | CE still overestimates 18 % of states at 185.6 KB: the problem is the loss, not capacity |
| Fraction of states seen | Overestimation on unseen states is 1.5–4× that on seen states and decreases with more data |

Figures: `figures/ablation_beta_eta.png`, `figures/ablation_size.png`, `figures/generalisation.png`.

## Run it

```bash
pip install numpy torch matplotlib
python nump.py        # BFS + A* sanity checks (181,440 states, max h* = 31)
python numpstep2.py   # pattern databases (exact and compressed)
python step3.py       # cross-entropy baseline (stand-alone)
python step4.py       # CE vs CEA vs compressed table  (~3 min on CPU)
python step5.py       # ablations                      (~14 min on CPU)
```

Seeds are fixed (`SEED = 0`); the A\* test instances are sampled with a fixed seed.
The scripts write their figures and CSV to the current directory; the copies kept in this
repository were moved to `figures/` and `results/`.

## Limitations (please read before quoting the numbers)

- **Near-admissible, not guaranteed.** CEA drives overestimation close to zero (≈ 10⁻⁵–10⁻⁶ in our runs)
  but does not prove h ≤ h\* everywhere.
- **Small scale.** 8-puzzle and a small MLP instead of the Rubik's Cube PDBs and large networks of the
  paper; the gain over the compressed table (≈ 9 % fewer expansions) is much smaller than in the paper.
- **Statistics.** One random seed and 50 A\* instances; differences such as 0 vs 1.1×10⁻⁵ are noise.
- **CE sub-optimality not observed** (0/50 non-optimal paths); the paper's theorem gives a bound, not a
  systematic failure.
- **Theory not verified.** We did not reproduce the proofs or measure the paper's generalisation bound;
  the generalisation ablation is a qualitative trend only.
- The paper's *delta heuristic* is not implemented (not needed on the 8-puzzle).

## Repository layout

```
nump.py  numpstep2.py  step3.py  step4.py  step5.py    code
figures/    ablation_beta_eta.png, ablation_size.png, generalisation.png
results/    ablations.csv
report/     Rapport_Learning_Admissible_Heuristics.pdf
slides/     Presentation_Learning_Admissible_Heuristics.pptx
requirements.txt
```

## Deliverables

- `report/Rapport_Learning_Admissible_Heuristics.pdf` — written report (French)
- `slides/Presentation_Learning_Admissible_Heuristics.pptx` — presentation (French)

## Reference

E. Futuhi, N. R. Sturtevant. *Learning Admissible Heuristics for A\*: Theory and Practice.* ICLR 2026.
arXiv:2509.22626.