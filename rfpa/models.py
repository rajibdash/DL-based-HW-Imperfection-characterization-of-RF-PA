"""Behavioural models: conventional (memoryless/memory polynomial) and neural (RVTDNN, numpy)."""
import numpy as np


def _delay(x, d):
    return np.r_[np.zeros(d, x.dtype), x[: len(x) - d]] if d else x


class MemoryPolynomial:
    """Memory polynomial y[n] = sum_{k odd} sum_m a_km x[n-m]|x[n-m]|^(k-1); LS fit.
    memory=1 gives the memoryless polynomial."""
    name = "MP"

    def __init__(self, order=7, memory=3):
        self.order, self.memory = order, memory
        self.name = "Memoryless poly" if memory == 1 else f"MP(K={order},M={memory})"

    def _basis(self, x):
        cols = []
        for m in range(self.memory):
            xm = _delay(x, m)
            for k in range(1, self.order + 1, 2):
                cols.append(xm * np.abs(xm) ** (k - 1))
        return np.stack(cols, 1)

    def fit(self, x, y):
        self.w, *_ = np.linalg.lstsq(self._basis(x), y, rcond=None)
        return self

    def predict(self, x):
        return self._basis(x) @ self.w

    def n_params(self):
        return 2 * len(self.w)  # real parameters

    def macs_per_sample(self):
        return 4 * len(self.w)  # complex MAC = 4 real MAC (basis generation ignored)


class RVTDNN:
    """Real-valued time-delay NN: inputs I/Q and |x| over a memory window -> MLP -> I/Q out.
    Trained with Adam on MSE, pure numpy."""

    def __init__(self, memory=4, hidden=(16, 16), epochs=300, lr=3e-3, batch=512, seed=0):
        self.memory, self.hidden, self.epochs, self.lr, self.batch = memory, hidden, epochs, lr, batch
        self.rng = np.random.default_rng(seed)
        self.name = f"RVTDNN(M={memory},H={'x'.join(map(str, hidden))})"

    def _feat(self, x):
        f = []
        for m in range(self.memory):
            xm = _delay(x, m)
            f += [xm.real, xm.imag, np.abs(xm)]
        return np.stack(f, 1)

    def _init(self, nin):
        sizes = [nin, *self.hidden, 2]
        self.W = [self.rng.standard_normal((a, b)) * np.sqrt(2 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def _forward(self, X):
        acts = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(np.tanh(z) if i < len(self.W) - 1 else z)
        return acts

    def fit(self, x, y):
        X = self._feat(x)
        self.xs = np.std(X)
        X = X / self.xs
        self.ys = np.std(np.r_[y.real, y.imag])
        T = np.stack([y.real, y.imag], 1) / self.ys
        self._init(X.shape[1])
        P = [p for pair in zip(self.W, self.b) for p in pair]
        m = [np.zeros_like(p) for p in P]
        v = [np.zeros_like(p) for p in P]
        t = 0
        n = len(X)
        for ep in range(self.epochs):
            lr = self.lr * (0.5 * (1 + np.cos(np.pi * ep / self.epochs)) * 0.97 + 0.03)
            idx = self.rng.permutation(n)
            for s in range(0, n, self.batch):
                bi = idx[s:s + self.batch]
                acts = self._forward(X[bi])
                d = 2 * (acts[-1] - T[bi]) / len(bi)
                grads = []
                for i in reversed(range(len(self.W))):
                    gW, gb = acts[i].T @ d, d.sum(0)
                    grads = [gW, gb] + grads
                    if i:
                        d = (d @ self.W[i].T) * (1 - acts[i] ** 2)
                t += 1
                for j, g in enumerate(grads):
                    m[j] = 0.9 * m[j] + 0.1 * g
                    v[j] = 0.999 * v[j] + 0.001 * g * g
                    P[j] -= lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
        return self

    def predict(self, x):
        o = self._forward(self._feat(x) / self.xs)[-1] * self.ys
        return o[:, 0] + 1j * o[:, 1]

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    def macs_per_sample(self):
        return sum(w.size for w in self.W)
