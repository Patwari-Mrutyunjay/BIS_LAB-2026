"""Program 2 - Gene Expression Algorithm for rainfall forecasting (BIS Lab, 1BF24CS214)."""
import random
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
random.seed(5)
rng = np.random.default_rng(5)

# ---------------- Dataset (synthetic historical days) ----------------
# Days are generated from the worked-example law  Rainfall = 4.2 (H - 0.65) sin(T) - P  plus small noise,
# so the evolved formula can be checked against a known answer.
N_DAYS = 200
T = rng.uniform(0, 10, N_DAYS)        # temperature index
P = rng.uniform(0, 5, N_DAYS)         # pressure index
H = rng.uniform(0.3, 1.0, N_DAYS)     # humidity
R = 4.2 * (H - 0.65) * np.sin(T) - P + rng.normal(0, 0.1, N_DAYS)
TRAIN = slice(0, 150)                 # first 150 days: evolve formulas
TEST = slice(150, None)               # last 50 days: check the best formula

# ---------------- GEA parameters (notebook) ----------------
POP_SIZE = 100
GENERATIONS = 500
CROSSOVER_RATE = 0.7
MUTATION_RATE = 0.05                  # per symbol
HEAD = 6
TAIL = HEAD + 1                       # tail length h(n-1)+1 for functions of arity up to 2
GENE_LEN = HEAD + TAIL
FUNCS = {"+": 2, "-": 2, "*": 2, "/": 2, "sin": 1, "cos": 1}
TERMS = ["T", "P", "H", "1", "2"]
TOURNAMENT_K = 3


def random_gene():
    head = [random.choice(list(FUNCS) + TERMS) for _ in range(HEAD)]
    tail = [random.choice(TERMS) for _ in range(TAIL)]         # tail holds terminals only
    return head + tail


def expression_tree(gene):
    """Gene expression: read the chromosome breadth-first and build the expression tree."""
    nodes, children = [gene[0]], [[]]
    queue, pos, q = [0], 1, 0
    while q < len(queue):
        n = queue[q]
        q += 1
        for _ in range(FUNCS.get(nodes[n], 0)):
            nodes.append(gene[pos])
            children.append([])
            children[n].append(len(nodes) - 1)
            queue.append(len(nodes) - 1)
            pos += 1
    return nodes, children


def evaluate(nodes, children, n, D):
    s = nodes[n]
    if s in D:
        return D[s]
    if s in ("1", "2"):
        return float(s)
    if FUNCS[s] == 1:
        x = evaluate(nodes, children, children[n][0], D)
        return np.sin(x) if s == "sin" else np.cos(x)
    a = evaluate(nodes, children, children[n][0], D)
    b = evaluate(nodes, children, children[n][1], D)
    if s == "+":
        return a + b
    if s == "-":
        return a - b
    if s == "*":
        return a * b
    return a / np.where(np.abs(b) < 1e-6, 1e-6, b)             # protected division


def to_text(nodes, children, n=0):
    s = nodes[n]
    if s in TERMS:
        return s
    if FUNCS[s] == 1:
        return f"{s}({to_text(nodes, children, children[n][0])})"
    return f"({to_text(nodes, children, children[n][0])} {s} {to_text(nodes, children, children[n][1])})"


def predict(gene, rows):
    nodes, children = expression_tree(gene)
    D = {"T": T[rows], "P": P[rows], "H": H[rows]}
    with np.errstate(all="ignore"):
        pred = np.broadcast_to(evaluate(nodes, children, 0, D), R[rows].shape)
    return pred


def fitness(gene, rows=TRAIN):
    """F = Fmax - mean absolute error, Fmax = 100 (higher is better)."""
    with np.errstate(all="ignore"):
        mae = np.mean(np.abs(predict(gene, rows) - R[rows]))
    if not np.isfinite(mae):
        mae = 1e6
    return 100 - mae


def tournament(pop, scores):
    contenders = random.sample(range(len(pop)), TOURNAMENT_K)
    return pop[max(contenders, key=lambda i: scores[i])]


def crossover(g1, g2):
    if random.random() < CROSSOVER_RATE:
        p = random.randint(1, GENE_LEN - 1)
        return g1[:p] + g2[p:], g2[:p] + g1[p:]
    return g1[:], g2[:]


def mutate(gene):
    out = gene[:]
    for k in range(GENE_LEN):
        if random.random() < MUTATION_RATE:
            out[k] = random.choice(list(FUNCS) + TERMS) if k < HEAD else random.choice(TERMS)
    return out


def gene_expression_algorithm():
    pop = [random_gene() for _ in range(POP_SIZE)]
    scores = [fitness(g) for g in pop]
    i = int(np.argmax(scores))
    best, best_f = pop[i][:], scores[i]
    for gen in range(1, GENERATIONS + 1):
        new_pop = [best[:]]                                  # elitism
        while len(new_pop) < POP_SIZE:
            c1, c2 = crossover(tournament(pop, scores), tournament(pop, scores))
            new_pop += [mutate(c1), mutate(c2)]
        pop = new_pop[:POP_SIZE]
        scores = [fitness(g) for g in pop]
        i = int(np.argmax(scores))
        if scores[i] > best_f:
            best, best_f = pop[i][:], scores[i]
        if gen % 50 == 0:
            print(f"Generation {gen:3d} | Best fitness: {best_f:.4f} | Train MAE: {100 - best_f:.4f} mm")
    return best


def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


if __name__ == "__main__":
    best = gene_expression_algorithm()
    nodes, children = expression_tree(best)
    print("\nBest gene       : " + " ".join(best[:HEAD]) + " | " + " ".join(best[HEAD:]))
    print("Evolved formula : Rainfall (mm) = " + to_text(nodes, children))
    pred = predict(best, TEST)
    print(f"Train MAE : {100 - fitness(best):.4f} mm")
    print(f"Test MAE  : {np.mean(np.abs(pred - R[TEST])):.4f} mm")
    print(f"Test R^2  : {r2(R[TEST], pred):.4f}")
    print("\nTest day |   T    |   P    |   H    | Actual mm | Predicted mm")
    for k in range(5):
        j = 150 + k
        print(f"{j + 1:8d} | {T[j]:6.2f} | {P[j]:6.2f} | {H[j]:6.2f} | {R[j]:9.2f} | {pred[k]:12.2f}")
