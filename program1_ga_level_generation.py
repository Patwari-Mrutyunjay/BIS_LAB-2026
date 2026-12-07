"""Program 1 - Genetic Algorithm for video game level generation (BIS Lab, 1BF24CS214)."""
import random

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
random.seed(7)

# ---------------- Problem definition ----------------
# A level is a row of 8 columns. Each column is one 3-bit gene (one tile).
TILES = {
    "000": "Flat",       # flat ground
    "001": "SmallPit",   # small pit: can be jumped over
    "010": "LargePit",   # large pit: impossible to jump over
    "011": "LowPlat",    # low platform (height 1)
    "100": "HighPlat",   # high platform (height 2)
    "101": "Enemy",      # enemy spawn point
    "110": "Coin",       # coin / reward block
    "111": "Exit",       # level exit goal
}
HEIGHT = {"Flat": 0, "SmallPit": 0, "LargePit": 0, "LowPlat": 1,
          "HighPlat": 2, "Enemy": 0, "Coin": 0, "Exit": 0}
PITS = ("SmallPit", "LargePit")
CHALLENGE_TILES = ("Enemy", "Coin", "SmallPit", "LowPlat", "HighPlat")
COLUMNS = 8
GENE_BITS = 3
CHROM_BITS = COLUMNS * GENE_BITS      # 24-bit chromosome
MAX_JUMP = 2                          # bot can climb or drop at most 2 height levels per jump
ENEMY_RUN = 3                         # 3 or more enemies in a row is frustrating
FRUSTRATION = 20                      # penalty per frustrating instance (notebook: -20)
MISSING_EXIT = 30                     # massive penalty if the bot cannot reach the exit

# ---------------- GA parameters ----------------
POP_SIZE = 30
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02                  # probability of flipping each bit
GENERATIONS = 100
TOURNAMENT_K = 3


def decode(bits):
    """Split the 24-bit chromosome into 8 tiles. Start is always flat ground, end is the exit."""
    tiles = [TILES[bits[k * GENE_BITS:(k + 1) * GENE_BITS]] for k in range(COLUMNS)]
    tiles[0], tiles[-1] = "Flat", "Exit"
    return tiles


def playability(tiles):
    """Bot walks left to right. Returns (progress from 0 to 1, reached_exit)."""
    i = 0
    while i < COLUMNS - 1:
        nxt = tiles[i + 1]
        if nxt == "LargePit":                       # impossible jump
            return i / (COLUMNS - 1), False
        if nxt == "SmallPit":                       # jump over the pit, land 2 columns ahead
            land = i + 2
            if land >= COLUMNS or tiles[land] in PITS or \
                    abs(HEIGHT[tiles[land]] - HEIGHT[tiles[i]]) > MAX_JUMP:
                return i / (COLUMNS - 1), False
            i = land
            continue
        if abs(HEIGHT[nxt] - HEIGHT[tiles[i]]) > MAX_JUMP:
            return i / (COLUMNS - 1), False
        i += 1
    return 1.0, True


def challenge_score(tiles):
    """Good mix of elements: number of distinct challenge tile types present."""
    return len({t for t in tiles if t in CHALLENGE_TILES})


def frustration_count(tiles):
    count = 0
    for a, b in zip(tiles, tiles[1:]):              # pit right after pit = blind jump
        if a in PITS and b in PITS:
            count += 1
    run = 0
    for t in tiles + ["End"]:                       # runs of enemies that are too crowded
        if t == "Enemy":
            run += 1
        else:
            if run >= ENEMY_RUN:
                count += 1
            run = 0
    return count


def fitness(bits):
    """Fitness = 10 x playability + 2 x challenge - frustration penalty (higher is better)."""
    tiles = decode(bits)
    progress, reached = playability(tiles)
    F = 10 * progress + 2 * challenge_score(tiles) - FRUSTRATION * frustration_count(tiles)
    if not reached:
        F -= MISSING_EXIT
    return F


# ---------------- Genetic operators ----------------
def random_chromosome():
    return "".join(random.choice("01") for _ in range(CHROM_BITS))


def tournament(pop, scores):
    contenders = random.sample(range(len(pop)), TOURNAMENT_K)
    return pop[max(contenders, key=lambda k: scores[k])]


def crossover(p1, p2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, CHROM_BITS - 1)
        return p1[:point] + p2[point:], p2[:point] + p1[point:]
    return p1, p2


def mutate(bits):
    return "".join(("1" if b == "0" else "0") if random.random() < MUTATION_RATE else b
                   for b in bits)


def genetic_algorithm():
    pop = [random_chromosome() for _ in range(POP_SIZE)]
    best = max(pop, key=fitness)
    for gen in range(1, GENERATIONS + 1):
        scores = [fitness(c) for c in pop]
        new_pop = [best]                                  # elitism: keep the best level so far
        while len(new_pop) < POP_SIZE:
            c1, c2 = crossover(tournament(pop, scores), tournament(pop, scores))
            new_pop += [mutate(c1), mutate(c2)]
        pop = new_pop[:POP_SIZE]
        current = max(pop, key=fitness)
        if fitness(current) > fitness(best):
            best = current
        if gen % 10 == 0:
            print(f"Generation {gen:3d} | Best fitness: {fitness(best):6.2f}")
    return best


def print_level(bits):
    tiles = decode(bits)
    print("\nColumn | Gene | Tile       | Height")
    for k, t in enumerate(tiles):
        print(f"{k + 1:6d} | {bits[k * GENE_BITS:(k + 1) * GENE_BITS]} | {t:10s} | {HEIGHT[t]}")
    progress, reached = playability(tiles)
    print(f"\nBot progress      : {progress:.2f} ({'exit reached' if reached else 'bot stuck'})")
    print(f"Challenge types   : {challenge_score(tiles)} | Frustration instances: {frustration_count(tiles)}")


if __name__ == "__main__":
    best = genetic_algorithm()
    print(f"\nBest chromosome : {' '.join(best[k:k + GENE_BITS] for k in range(0, CHROM_BITS, GENE_BITS))}")
    print(f"Best fitness    : {fitness(best):.2f}")
    print_level(best)
