import numpy as np

h = 0.75
pts = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, h]])
n_angles = 2_000_000
theta = (np.arange(n_angles) + 0.5) * (np.pi / n_angles)
u = np.vstack([np.cos(theta), np.sin(theta)])

# Directional shadow width b_I(theta) = max(x . u) - min(x . u)
proj = pts @ u
b_theta = proj.max(axis=0) - proj.min(axis=0)
delta_num = 0.5 * (np.pi / n_angles) * np.sum(b_theta)
delta_exact = 1.0 + np.hypot(1.0, h)
detour = delta_num - 2.0

assert abs(delta_num - delta_exact) < 1e-12
print(f"h = {h:.2f} | Crofton half-integral = {delta_num:.15f}")
print(f"Exact half-perim = {delta_exact:.15f} | detour = {detour:.15f}")
