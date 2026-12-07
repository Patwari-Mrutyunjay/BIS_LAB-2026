"""Program 6 - Ant Colony Optimization for smart garbage collection (BIS Lab, 1BF24CS214)."""
import itertools
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
rng = np.random.default_rng(6)

# ---------------- Problem definition ----------------
DEPOT = ("Depot", 0, 0, 0)
BINS = [  # name, x (km), y (km), fill level (%)
    ("A", 2, 0, 85), ("B", 2, 2, 40), ("C", 0, 2, 75),
    ("D", 4, 2, 90), ("E", 4, 0, 72), ("F", 1, 4, 78),
]
FILL_LIMIT = 70                                              # only bins over 70 % full are emptied
NODES = [DEPOT] + [b for b in BINS if b[3] > FILL_LIMIT]     # depot + bins to visit
NAMES = [n[0] for n in NODES]
XY = np.array([[n[1], n[2]] for n in NODES], dtype=float)
K = len(NODES)
DIST = np.sqrt(((XY[:, None, :] - XY[None, :, :]) ** 2).sum(-1))
ETA = np.zeros((K, K))
ETA[DIST > 0] = 1.0 / DIST[DIST > 0]                         # heuristic: 1 / distance

# ---------------- ACO parameters (notebook worked example) ----------------
N_ANTS = 10
ITERATIONS = 100
ALPHA, BETA = 1.0, 1.0
RHO = 0.5                                                    # evaporation rate
Q = 10.0                                                     # pheromone deposit constant
TAU0 = 0.1                                                   # initial pheromone


def tour_length(tour):
    path = [0] + tour + [0]
    return sum(DIST[path[k], path[k + 1]] for k in range(len(path) - 1))


def build_tour(tau):
    """One ant starts at the depot and picks the next bin with probability ~ tau^a * eta^b."""
    unvisited, tour, current = list(range(1, K)), [], 0
    while unvisited:
        w = np.array([(tau[current, j] ** ALPHA) * (ETA[current, j] ** BETA) for j in unvisited])
        nxt = unvisited[rng.choice(len(unvisited), p=w / w.sum())]
        tour.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return tour


def ant_colony():
    tau = np.full((K, K), TAU0)
    best_tour, best_len = None, np.inf
    for t in range(1, ITERATIONS + 1):
        tours = [build_tour(tau) for _ in range(N_ANTS)]
        lengths = [tour_length(tr) for tr in tours]
        k = int(np.argmin(lengths))
        if lengths[k] < best_len:
            best_len, best_tour = lengths[k], tours[k][:]
        tau *= (1 - RHO)                                     # evaporation on every road
        for tr, L in zip(tours, lengths):                    # each ant deposits Q / L on its roads
            path = [0] + tr + [0]
            for a, b in zip(path, path[1:]):
                tau[a, b] += Q / L
                tau[b, a] += Q / L
        if t == 1 or t % 20 == 0:
            print(f"Iteration {t:3d} | Best route length: {best_len:.3f} km")
    return best_tour, best_len


def route_text(tour):
    return " -> ".join(["Depot"] + [NAMES[i] for i in tour] + ["Depot"])


if __name__ == "__main__":
    print("Bins (fill level %) and whether they are emptied this round:")
    for name, x, y, fill in [DEPOT] + BINS:
        print(f"  {name:6s} at ({x}, {y}) km | fill {fill:3d}% | {'EMPTY' if fill > FILL_LIMIT or name == 'Depot' else 'skip'}")
    print()
    best_tour, best_len = ant_colony()
    print(f"\nBest route : {route_text(best_tour)}")
    print(f"Distance   : {best_len:.3f} km")
    brute = min(itertools.permutations(range(1, K)), key=lambda p: tour_length(list(p)))
    print(f"Check (brute force over all {len(list(itertools.permutations(range(1, K))))} orders) : "
          f"{tour_length(list(brute)):.3f} km")
    full = [DEPOT] + BINS
    full_len = 0.0
    seq = [0, 1, 2, 3, 4, 5, 6, 0]                           # every bin in fixed order, no selection
    for a, b in zip(seq, seq[1:]):
        full_len += np.hypot(full[a][1] - full[b][1], full[a][2] - full[b][2])
    print(f"Fixed route visiting all six bins: {full_len:.3f} km")
