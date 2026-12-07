"""Program 7 - Parallel Cellular Algorithm for pattern recognition (BIS Lab, 1BF24CS214)."""
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")

# ---------------- Problem definition ----------------
SAMPLES = np.array([2.0, 4.0, 6.0])     # sample feature values (stroke lengths) of one pattern class


def f(x):
    """Minimise the squared distance to all samples: the prototype that best represents the class."""
    return float(np.sum((x - SAMPLES) ** 2))


# ---------------- Cellular algorithm parameters (notebook worked example) ----------------
N_CELLS = 4                             # cells arranged in a ring
STEP = 0.5                              # step factor r
START = np.array([0.0, 8.0, 3.0, 6.0])  # initial x of each cell (notebook example)


def neighbours(i):
    return [(i - 1) % N_CELLS, (i + 1) % N_CELLS]      # left and right cell on the ring


def parallel_step(x):
    """All cells are updated together, each reading the OLD states of its neighbours."""
    fx = [f(v) for v in x]
    new = x.copy()
    for i in range(N_CELLS):
        best = min(neighbours(i), key=lambda j: fx[j])     # best neighbour (lowest f)
        new[i] = x[i] + STEP * (x[best] - x[i])
    return new


def run(T, show_tables=True):
    x = START.copy()
    best_x, best_f = None, np.inf
    for t in range(1, T + 1):
        x = parallel_step(x)
        fx = [f(v) for v in x]
        if show_tables:
            print(f"Iteration {t}")
            print("Cell |   x    |  f(x)")
            for i in range(N_CELLS):
                print(f"C{i + 1:<4d}| {x[i]:6.2f} | {fx[i]:7.2f}")
        k = int(np.argmin(fx))
        if fx[k] < best_f:
            best_x, best_f = x[k], fx[k]
        if show_tables:
            print(f"Best so far: x = {best_x:.2f}, f = {best_f:.2f}\n")
    return best_x, best_f


if __name__ == "__main__":
    print("Run 1: notebook setting (T = 2 iterations)\n")
    bx, bf = run(2)
    print(f"Best prototype after 2 iterations: x = {bx:.2f}, f(x) = {bf:.2f}")
    bx20, bf20 = run(20, show_tables=False)
    print(f"\nRun 2: same algorithm with T = 20 iterations -> best x = {bx20:.3f}, f(x) = {bf20:.3f}")
    print(f"Exact optimum (mean of the samples) = {SAMPLES.mean():.1f}, f(x) = {f(SAMPLES.mean()):.1f}")
