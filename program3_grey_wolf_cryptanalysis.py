"""Program 3 - Grey Wolf Optimizer for cryptanalysis of a substitution cipher (BIS Lab, 1BF24CS214)."""
import string
import numpy as np

print("Name: Patwari Mrutyunjay Prakash USN: 1BF24CS214")
rng = np.random.default_rng(3)

# ---------------- Problem definition ----------------
PLAIN_TEXT = (
    "the weather report said that the rain would stop by the evening and the wind would carry "
    "the smell of wet earth across the valley. farmers walked out to their fields to check the young "
    "wheat and the children ran along the river bank looking for smooth stones to skip across the water. "
    "in the old market square the traders packed their carts early and talked about prices, harvests, "
    "and the long road to the coast where ships waited with cargo from distant lands. every morning the "
    "bells of the small church rang out over the rooftops, calling the villagers to gather for a few "
    "quiet minutes before the day began in earnest. a letter arrived at the post office carrying news "
    "that a school would open near the hills next spring, and everyone agreed that this was good news "
    "for the town."
)
ALPHA = string.ascii_lowercase
# Typical English letter frequencies in percent (a to z)
ENGLISH_FREQ = np.array([8.2, 1.5, 2.8, 4.3, 12.7, 2.2, 2.0, 6.1, 7.0, 0.15, 0.8, 4.0, 2.4,
                         6.7, 7.5, 1.9, 0.1, 6.0, 6.3, 9.1, 2.8, 1.0, 2.4, 0.15, 2.0, 0.07]) / 100
PLAIN = np.array([ALPHA.index(c) for c in PLAIN_TEXT if c in ALPHA])
N = len(PLAIN)
KEY = rng.permutation(26)              # secret key: plain letter i is sent as cipher letter KEY[i]
CIPHER = KEY[PLAIN]                    # intercepted ciphertext (letter indices)
EXPECTED = ENGLISH_FREQ * N            # expected letter counts E_i for English text of length N

# ---------------- GWO parameters ----------------
PACK = 40                              # number of wolves (candidate keys)
ITERATIONS = 200


def decode_key(x):
    """Wolf position (26 reals in [0, 1]) -> key: ranking of the values gives cipher -> plain mapping."""
    return np.argsort(x)


def chi_square(x):
    """F = sum (O_i - E_i)^2 / E_i over the 26 letters. Lower is better; 0 means perfect English counts."""
    plain = decode_key(x)[CIPHER]
    observed = np.bincount(plain, minlength=26)
    return float(np.sum((observed - EXPECTED) ** 2 / EXPECTED))


def accuracy(x):
    return float(np.mean(decode_key(x)[CIPHER] == PLAIN))


def preview(x, n=40):
    return "".join(ALPHA[c] for c in decode_key(x)[CIPHER][:n])


def grey_wolf_optimizer():
    X = rng.random((PACK, 26))
    fit = np.array([chi_square(x) for x in X])
    print("Iter | best chi-square F | key accuracy | decrypted text (first 40 letters)")
    for t in range(1, ITERATIONS + 1):
        order = np.argsort(fit)
        alpha, beta, delta = X[order[0]].copy(), X[order[1]].copy(), X[order[2]].copy()
        a = 2 - 2 * t / ITERATIONS                      # a decreases linearly from 2 to 0
        for i in range(PACK):
            moved = []
            for leader in (alpha, beta, delta):
                A = 2 * a * rng.random(26) - a
                C = 2 * rng.random(26)
                D = np.abs(C * leader - X[i])
                moved.append(leader - A * D)
            X[i] = np.clip(sum(moved) / 3, 0, 1)        # X(t+1) = (X1 + X2 + X3) / 3
            fit[i] = chi_square(X[i])
        if t == 1 or t % 20 == 0:
            b = int(np.argmin(fit))
            print(f"{t:4d} | {fit[b]:17.2f} | {accuracy(X[b]) * 100:11.1f}% | {preview(X[b])}")
    return X[int(np.argmin(fit))]


if __name__ == "__main__":
    print(f"Ciphertext length N = {N} letters")
    print(f"Ciphertext preview : {''.join(ALPHA[c] for c in CIPHER[:40])}\n")
    best = grey_wolf_optimizer()
    key = decode_key(best)
    print("\nRecovered key (cipher -> plain) : " + " ".join(f"{ALPHA[c]}>{ALPHA[key[c]]}" for c in range(26)))
    true_inv = np.argsort(KEY)
    print("True key      (cipher -> plain) : " + " ".join(f"{ALPHA[c]}>{ALPHA[true_inv[c]]}" for c in range(26)))
    print(f"\nFinal chi-square F (recovered key) : {chi_square(best):.2f}")
    print(f"Chi-square F with the true key     : {float(np.sum((np.bincount(true_inv[CIPHER], minlength=26) - EXPECTED) ** 2 / EXPECTED)):.2f}")
    print(f"Letters decrypted correctly        : {accuracy(best) * 100:.1f}%")
    print(f"Decrypted text : {''.join(ALPHA[c] for c in key[CIPHER][:120])}")
