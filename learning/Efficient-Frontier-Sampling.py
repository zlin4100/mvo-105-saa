import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from scipy.optimize import minimize

# ---- 1) inputs (replace with your real mu, Sigma) ----
mu = np.array([0.024, 0.040, 0.130, 0.078])  # annual exp returns
Sigma = np.array([
    [0.000004, -0.000006,  0.000071, -0.000041],
    [-0.000006, 0.000705, -0.000805, -0.000042],
    [0.000071, -0.000805, 0.068733, -0.000348],
    [-0.000041,-0.000042, -0.000348, 0.008157],
])

n = len(mu)
bounds = [(0.0, 1.0)] * n
cons_sum = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
w0 = np.ones(n) / n

def port_ret(w): return float(w @ mu)
def port_var(w): return float(w @ Sigma @ w)
def port_vol(w): return sqrt(max(port_var(w), 0.0))

# ---- 2) Method A: vary lambda ----
lambdas = np.logspace(-1, 2, 30)  # 0.1..100
A = []
for lam in lambdas:
    def obj(w):  # maximize mu - 0.5*lam*var  <=> minimize -(mu)+0.5*lam*var
        return -(w @ mu) + 0.5 * lam * (w @ Sigma @ w)
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=[cons_sum])
    w = res.x
    A.append((port_vol(w), port_ret(w)))
A = np.array(A)

# ---- 3) Method B: max return s.t. vol <= cap ----
targets = np.linspace(A[:,0].min(), A[:,0].max(), 25)
B = []
for cap in targets:
    cons_vol = {"type": "ineq", "fun": lambda w, c=cap: c - port_vol(w)}
    def obj(w): return -(w @ mu)
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=[cons_sum, cons_vol])
    w = res.x
    B.append((port_vol(w), port_ret(w)))
B = np.array(B)

# ---- 4) plot ----
plt.scatter(A[:,0]*100, A[:,1]*100, label="Method A: vary λ", marker="o")
plt.scatter(B[:,0]*100, B[:,1]*100, label="Method B: max return s.t. σ≤cap", marker="x")
plt.xlabel("Volatility σ (%)")
plt.ylabel("Expected return μ (%)")
plt.title("Efficient frontier sampling: λ-sweep vs σ-cap sweep")
plt.grid(True)
plt.legend()
plt.show()
