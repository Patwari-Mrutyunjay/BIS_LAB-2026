"""Program 5 - Particle Swarm Optimization for smart irrigation (BIS Lab, 1BF24CS214)."""
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
rng = np.random.default_rng(5)

# ---------------- Problem definition ----------------
ZONES = ["A", "B", "C"]
CURRENT = np.array([20.0, 30.0, 35.0])    # current soil moisture (%)
DESIRED = np.array([40.0, 40.0, 40.0])    # desired soil moisture (%)
GAIN = np.array([0.5, 0.3, 0.25])         # moisture gained per litre (% per L), depends on soil
MAX_WATER = 60.0                          # pump / tank limit per zone (L)
D_WEIGHT = 5.0                            # notebook: F(x) = W + 5 D


def moisture(w):
    return np.clip(CURRENT + GAIN * w, 0, 100)


def evaluate(w):
    W = w.sum()                                    # total water consumed (L)
    D = np.sum(np.abs(DESIRED - moisture(w)))      # total soil moisture deviation (%)
    return W + D_WEIGHT * D, W, D


# ---------------- PSO parameters (notebook worked example) ----------------
N_PARTICLES = 30
ITERATIONS = 100
W_INERTIA = 0.7
C1, C2 = 2.0, 2.0
V_MAX = 10.0


def pso():
    x = rng.uniform(0, MAX_WATER, (N_PARTICLES, len(ZONES)))
    v = rng.uniform(-1, 1, (N_PARTICLES, len(ZONES)))
    f = np.array([evaluate(p)[0] for p in x])
    pbest, pbest_f = x.copy(), f.copy()
    g = int(np.argmin(pbest_f))
    gbest, gbest_f = pbest[g].copy(), pbest_f[g]
    print("Initial particle evaluation (first 3 particles)")
    print("Particle | Water W (L) | Deviation D (%) | Fitness F")
    for i in range(3):
        F, W, D = evaluate(x[i])
        print(f"P{i + 1:<8d} | {W:11.1f} | {D:15.2f} | {F:9.2f}")
    print()
    for t in range(1, ITERATIONS + 1):
        for i in range(N_PARTICLES):
            r1, r2 = rng.random(len(ZONES)), rng.random(len(ZONES))
            v[i] = W_INERTIA * v[i] + C1 * r1 * (pbest[i] - x[i]) + C2 * r2 * (gbest - x[i])
            v[i] = np.clip(v[i], -V_MAX, V_MAX)
            x[i] = np.clip(x[i] + v[i], 0, MAX_WATER)
            f[i] = evaluate(x[i])[0]
            if f[i] < pbest_f[i]:
                pbest[i], pbest_f[i] = x[i].copy(), f[i]
                if f[i] < gbest_f:
                    gbest, gbest_f = x[i].copy(), f[i]
        if t == 1 or t % 20 == 0:
            print(f"Iteration {t:3d} | gbest fitness F = {gbest_f:8.3f}")
    return gbest


if __name__ == "__main__":
    best = pso()
    F, W, D = evaluate(best)
    print("\nOptimised water allocation")
    print("Zone | Current % | Water (L) | Final moisture % | Desired %")
    for k, z in enumerate(ZONES):
        print(f"{z:4s} | {CURRENT[k]:9.1f} | {best[k]:9.2f} | {moisture(best)[k]:16.2f} | {DESIRED[k]:9.1f}")
    print(f"\nTotal water W = {W:.2f} L | Deviation D = {D:.4f} % | Fitness F = {F:.2f}")
    equal = np.full(len(ZONES), 40.0)
    print(f"Equal allocation of 40 L per zone: F = {evaluate(equal)[0]:.2f}")
