import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

df = pd.read_csv("xy_data.csv")
x_data = df["x"].values
y_data = df["y"].values

def curve_xy(t, theta, M, X):
    exp_term = np.exp(M * np.abs(t))
    sin_03t = np.sin(0.3 * t)
    x = t * np.cos(theta) - exp_term * sin_03t * np.sin(theta) + X
    y = 42 + t * np.sin(theta) + exp_term * sin_03t * np.cos(theta)
    return x, y

def objective(params):
    # undo the rotation to recover t and v, then check if v matches
    theta_deg, M, X = params
    theta = np.radians(theta_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    u = (x_data - X) * cos_t + (y_data - 42) * sin_t
    v = -(x_data - X) * sin_t + (y_data - 42) * cos_t

    v_expected = np.exp(M * np.abs(u)) * np.sin(0.3 * u)
    residual = v - v_expected

    # penalize if t falls outside [6, 60]
    penalty = np.sum(np.maximum(0, 6 - u)**2 + np.maximum(0, u - 60)**2)
    return np.sum(residual**2) + 1000 * penalty

bounds = [(0.1, 49.9), (-0.05, 0.05), (0.1, 99.9)]
result = differential_evolution(objective, bounds, seed=42, maxiter=1000,
                                tol=1e-12, polish=True, popsize=30)

theta_deg, M, X = result.x
theta_rad = np.radians(theta_deg)

print(f"theta = {theta_deg:.4f} deg  ({theta_rad:.6f} rad)")
print(f"M     = {M:.6f}")
print(f"X     = {X:.4f}")

# plot
t_plot = np.linspace(6.001, 59.999, 2000)
xc, yc = curve_xy(t_plot, theta_rad, M, X)

plt.figure()
plt.scatter(x_data, y_data, s=3, alpha=0.3, color='dodgerblue', label='data')
plt.plot(xc, yc, 'r-', lw=1.5, alpha=0.8, label='fit')
plt.xlabel('x')
plt.ylabel('y')
plt.title(f'theta={theta_deg:.1f}, M={M:.4f}, X={X:.1f}')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
