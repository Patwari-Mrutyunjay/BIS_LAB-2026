"""Program 4 - Cuckoo Search for smart timetable generation (BIS Lab, 1BF24CS214)."""
import math
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
rng = np.random.default_rng(4)

# ---------------- Problem definition ----------------
CLASSES = ["Class_A", "Class_B", "Class_C"]
SUBJECTS = ["Math", "Physics", "English", "Computer", "Chemistry"]
TEACHER = {"Math": "T1", "Computer": "T1", "Physics": "T2", "Chemistry": "T2", "English": "T3"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri"]
PERIODS = 5
SLOTS = len(DAYS) * PERIODS           # 25 periods per class per week
ROOMS = 2                             # rooms available in each period
REQUIRED = 2                          # periods per subject per class per week
S = len(SUBJECTS)
LEVELS = S + 1                        # code 0 = free period, codes 1..5 = subjects
DIM = len(CLASSES) * SLOTS            # one nest = one whole timetable

# ---------------- Cuckoo Search parameters ----------------
N_NESTS = 25
PA = 0.25                             # discovery probability: worst 25 % of nests abandoned
MAX_ITER = 100
BETA = 1.5                            # Levy exponent
STEP = 0.5                            # step size alpha
W_FAC, W_ROOM, W_MISS, W_UNEVEN = 10, 10, 5, 2


def decode(x):
    codes = np.floor(np.clip(x, 0, LEVELS - 1e-9)).astype(int)
    return codes.reshape(len(CLASSES), SLOTS)


def fitness(x):
    """F(T) = 10 Cf + 10 Cr + 5 M + 2 U. Lower is better, 0 is an ideal timetable."""
    codes = decode(x)
    Cf = Cr = U = 0
    for s in range(SLOTS):
        teachers, busy = [], 0
        for c in range(len(CLASSES)):
            if codes[c, s]:
                teachers.append(TEACHER[SUBJECTS[codes[c, s] - 1]])
                busy += 1
        for t in set(teachers):
            Cf += max(0, teachers.count(t) - 1)           # teacher needed by two classes at once
        Cr += max(0, busy - ROOMS)                        # more classes than rooms in this period
    M = 0
    for c in range(len(CLASSES)):
        for k in range(1, S + 1):
            M += max(0, REQUIRED - int(np.sum(codes[c] == k)))   # missing subject periods
        for d in range(len(DAYS)):
            day = codes[c, d * PERIODS:(d + 1) * PERIODS]
            for k in range(1, S + 1):
                U += max(0, int(np.sum(day == k)) - 1)            # same subject twice in one day
    return W_FAC * Cf + W_ROOM * Cr + W_MISS * M + W_UNEVEN * U, (Cf, Cr, M, U)


def levy_step(size):
    """Mantegna's algorithm: mostly small steps, sometimes large jumps."""
    sigma = (math.gamma(1 + BETA) * math.sin(math.pi * BETA / 2) /
             (math.gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / BETA)


def random_nest():
    return rng.uniform(0, LEVELS, DIM)


def cuckoo_search():
    nests = np.array([random_nest() for _ in range(N_NESTS)])
    fit = np.array([fitness(x)[0] for x in nests])
    i = int(np.argmin(fit))
    best, best_f = nests[i].copy(), fit[i]
    for t in range(1, MAX_ITER + 1):
        # 1. new solutions by Levy flight; a random nest is replaced if the new one is better
        for i in range(N_NESTS):
            new = np.clip(nests[i] + STEP * levy_step(DIM) * (nests[i] - best), 0, LEVELS - 1e-9)
            j = int(rng.integers(N_NESTS))
            f_new = fitness(new)[0]
            if f_new < fit[j]:
                nests[j], fit[j] = new, f_new
        # 2. abandon the worst fraction and build new random timetables in their place
        for w in np.argsort(fit)[-int(PA * N_NESTS):]:
            nests[w] = random_nest()
            fit[w] = fitness(nests[w])[0]
        # 3. keep track of the best timetable
        i = int(np.argmin(fit))
        if fit[i] < best_f:
            best, best_f = nests[i].copy(), fit[i]
        if t == 1 or t % 10 == 0:
            print(f"Iteration {t:3d} | Best fitness F(T) = {best_f:.0f}")
    return best


def print_timetable(x):
    codes = decode(x)
    for c, name in enumerate(CLASSES):
        print(f"\n{name}")
        print(f"{'Day':6s}" + "".join(f"{'P' + str(p + 1):<10s}" for p in range(PERIODS)))
        for d, day in enumerate(DAYS):
            cells = ["Free" if codes[c, d * PERIODS + p] == 0 else SUBJECTS[codes[c, d * PERIODS + p] - 1]
                     for p in range(PERIODS)]
            print(f"{day:6s}" + "".join(f"{cell:<10s}" for cell in cells))


if __name__ == "__main__":
    best = cuckoo_search()
    total, (Cf, Cr, M, U) = fitness(best)
    print(f"\nBest fitness F(T) = {total}  (Cf={Cf}, Cr={Cr}, M={M}, U={U})")
    print_timetable(best)
