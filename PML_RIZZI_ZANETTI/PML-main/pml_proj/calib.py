import numpy as np
import time
import slds

GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
N_PILOT = 200
SEQ_LEN = 200
ORIGIN_LO, ORIGIN_HI = 60, 160  

# Shannon entropy of mu
def entropy(mu):
    mu = np.clip(mu, 1e-12, 1.0)
    return float(-(mu * np.log(mu)).sum())

# Terminal mode accuracy and fraction of origins with H(mu_T) >= 0.75
def terminal_accuracy(sigma_r, seed):  
    rng = np.random.default_rng(seed)
    correct = 0
    n_high = 0

    for _ in range(N_PILOT):
        T = int(rng.integers(ORIGIN_LO, ORIGIN_HI + 1))
        modes, x = slds.simulate(T, rng)
        y = slds.observe(x, sigma_r, rng)
        mu, *_ = slds.run_imm(y, sigma_r)
        correct += int(mu.argmax() == modes[-1])
        n_high += int(entropy(mu) >= 0.75)

    return correct / N_PILOT, n_high / N_PILOT

if __name__ == "__main__":
    t0 = time.time()
    print(f"{'sigma_r':>8} {'term_acc':>9} {'frac_high':>10}")
    accs = {}

    for s in GRID:
        a, fh = terminal_accuracy(s, seed=12345)
        accs[s] = a
        print(f"{s:>8} {a:>9.3f} {fh:>10.3f}")
        
    print(f"elapsed {time.time()-t0:.1f}s")



