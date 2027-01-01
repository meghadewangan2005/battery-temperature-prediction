"""Predict cell surface temperature 60 s ahead on NASA discharge cycles.
Train: B0005, B0006.  Choose lambda: B0007.  Test once: B0018.
Needs: numpy, scipy, matplotlib.  Run: python battery_test.py"""
import os, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat

# Unofficial public copy of NASA PCoE files; the official source is data.nasa.gov
URL = ("https://raw.githubusercontent.com/Hankxu-316/"
       "Visual-analysis-system-for-lithium-battery-health-status/main/data/")
DT, L, H = 10, 6, 6          # 10 s step, 60 s of history, 60 s ahead
TRAIN, VAL, TEST = ["B0005", "B0006"], ["B0007"], ["B0018"]

def cycles(cell):
    path = f"data/{cell}.mat"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL + cell + ".mat", path)
    for c in loadmat(path, simplify_cells=True)[cell]["cycle"]:
        if c["type"] != "discharge":
            continue
        d, amb = c["data"], float(c["ambient_temperature"])
        t = d["Time"]
        g = np.arange(0, t[-1], DT)          # put samples on an even time grid
        V, I, T = (np.interp(g, t, d[k]) for k in
                   ("Voltage_measured", "Current_measured", "Temperature_measured"))
        yield V, I, T, amb

def windows(cells):
    X, y, now, cyc = [], [], [], []
    n = 0
    for cell in cells:
        for V, I, T, amb in cycles(cell):
            for i in range(L - 1, len(T) - H):   # windows never cross cycles
                s = slice(i - L + 1, i + 1)
                X.append(np.r_[V[s], I[s], T[s] - amb])
                y.append(T[i + H] - T[i])        # target: temperature CHANGE
                now.append((I[i], T[i] - amb, T[i]))
                cyc.append(n)
            n += 1
    return np.array(X), np.array(y), np.array(now), np.array(cyc)

tr, va, te = windows(TRAIN), windows(VAL), windows(TEST)
mu, sd = tr[0].mean(0), tr[0].std(0) + 1e-9      # scaling from training only

# Surface heat balance  dT/dt = a*I^2 - b*(T - Tamb), fitted on training data
def fit_physics(cells):
    A, r = [], []
    for cell in cells:
        for V, I, T, amb in cycles(cell):
            A += list(np.c_[I[:-1] ** 2, -(T[:-1] - amb)])
            r += list(np.diff(T) / DT)
    return np.linalg.lstsq(np.array(A), np.array(r), rcond=None)[0]

a, b = fit_physics(TRAIN)

def physics_change(now):                         # assumes current stays the same
    I, rise = now[:, 0], now[:, 1].copy()
    start = rise.copy()
    for _ in range(H):
        rise += DT * (a * I ** 2 - b * rise)
    return rise - start

def train_net(lam, seed, epochs=40, hidden=32, lr=3e-3):
    rng = np.random.default_rng(seed)
    X, y = (tr[0] - mu) / sd, tr[1]
    p = physics_change(tr[2])
    W = [rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], hidden)), np.zeros(hidden),
         rng.normal(0, 1 / np.sqrt(hidden), hidden), np.zeros(1)]
    m, v, k = [0 * w for w in W], [0 * w for w in W], 0
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for s in range(0, len(X), 256):
            j = order[s:s + 256]
            h = np.tanh(X[j] @ W[0] + W[1])
            out = h @ W[2] + W[3]
            # gradient of  mean((out-y)^2) + lam * mean((out-p)^2)
            g = 2 * ((out - y[j]) + lam * (out - p[j])) / len(j)
            gh = np.outer(g, W[2]) * (1 - h ** 2)
            grads = [X[j].T @ gh, gh.sum(0), h.T @ g, np.array([g.sum()])]
            k += 1
            for n in range(4):                   # Adam optimiser
                m[n] = .9 * m[n] + .1 * grads[n]
                v[n] = .999 * v[n] + .001 * grads[n] ** 2
                W[n] -= lr * (m[n] / (1 - .9 ** k)) / (np.sqrt(v[n] / (1 - .999 ** k)) + 1e-8)
    return lambda Z: np.tanh((Z - mu) / sd @ W[0] + W[1]) @ W[2] + W[3]

def rmse(e): return float(np.sqrt(np.mean(e ** 2)))
def mae(e):  return float(np.mean(np.abs(e)))

# Ridge regression baseline
Z = np.c_[(tr[0] - mu) / sd, np.ones(len(tr[0]))]
w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ tr[1])
ridge = np.c_[(te[0] - mu) / sd, np.ones(len(te[0]))] @ w

# Choose lambda using the VALIDATION cell only
scores = {l: np.mean([rmse(train_net(l, s)(va[0]) - va[1]) for s in range(3)])
          for l in (0.01, 0.1, 0.3, 1.0)}
best = min(scores, key=scores.get)

print(f"windows: train {len(tr[1])}, val {len(va[1])}, test {len(te[1])}")
print(f"physics fit: a={a:.3g}, b={b:.3g}")
print("validation RMSE by lambda:", {k: round(float(s), 4) for k, s in scores.items()})
print("chosen lambda:", best)
print(f"\nTEST cell {TEST[0]} (deg C)      RMSE            MAE")
for name, pred in [("No change (persistence)", 0 * te[1]),
                   ("Physics equation only", physics_change(te[2])),
                   ("Ridge regression", ridge)]:
    print(f"{name:28s}{rmse(pred - te[1]):.4f}          {mae(pred - te[1]):.4f}")
preds = {}
for name, lam in [("Network, lambda=0", 0.0), ("Network + physics", best)]:
    runs = [train_net(lam, s)(te[0]) for s in range(5)]
    r = [rmse(x - te[1]) for x in runs]; q = [mae(x - te[1]) for x in runs]
    preds[name] = runs[0]
    print(f"{name:28s}{np.mean(r):.4f}+-{np.std(r):.4f}  {np.mean(q):.4f}+-{np.std(q):.4f}")

k = te[3] == te[3][0]                            # first test cycle
minutes = (np.arange(k.sum()) + L - 1 + H) * DT / 60
plt.figure(figsize=(7, 3.5))
plt.plot(minutes, te[2][k, 2] + te[1][k], "k", label="Measured")
for name, p in preds.items():
    plt.plot(minutes, te[2][k, 2] + p[k], "--", label=name)
plt.xlabel("Time (min)"); plt.ylabel("Surface temperature (deg C)")
plt.legend(); plt.tight_layout(); plt.savefig("prediction.png", dpi=200)

# ---- Error analysis: where do the errors come from? ----
def current_change(cells):
    out = []
    for cell in cells:
        for V, I, T, amb in cycles(cell):
            for i in range(L - 1, len(T) - H):
                out.append(np.ptp(I[i:i + H + 1]) > 0.5)   # load switches within horizon
    return np.array(out)

sw = current_change(TEST)
net0 = train_net(0.0, 0); netp = train_net(best, 0)
print(f"\nwindows with a load change in the next 60 s: {100 * sw.mean():.1f}%")
print("RMSE (seed 0)              steady load   load change")
for name, p in [("Ridge regression", ridge), ("Network, lambda=0", net0(te[0])),
                ("Network + physics", netp(te[0]))]:
    e = p - te[1]
    print(f"{name:28s}{rmse(e[~sw]):.4f}        {rmse(e[sw]):.4f}")
for cell in TRAIN + VAL + TEST:
    c = list(cycles(cell))
    print(cell, "discharge cycles:", len(c), "ambient:", sorted({x[3] for x in c}),
          "median discharge current:", round(float(np.median([np.median(x[1]) for x in c])), 2))

plt.figure(figsize=(7, 3))
for name, p in [("Ridge", ridge), ("Network, lambda=0", net0(te[0])), ("Network + physics", netp(te[0]))]:
    plt.plot(minutes, (p - te[1])[k], label=name)
plt.axhline(0, color="k", lw=.6)
plt.xlabel("Time (min)"); plt.ylabel("Error (deg C)")
plt.legend(); plt.tight_layout(); plt.savefig("errors.png", dpi=200)
