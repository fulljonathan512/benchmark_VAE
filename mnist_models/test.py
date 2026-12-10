from math import sqrt

import deterministic_gaussian_sampling
import numpy as np
import matplotlib.pyplot as plt
import torch

torch.set_printoptions(threshold=float("inf"))

N = 3 #dimensions
L = 10  #number of points

g2d = deterministic_gaussian_sampling.GaussianToDiracApproximation()

approx = np.zeros((L, N))
approx1 = np.zeros((L, N))

Sigma = np.array([[0.5, 0,0],
                  [0, 0.7,0],
                  [0,0, 1]])

mu = torch.rand(64,N)
var = torch.rand(64,N)




result = g2d.approximate_double(
    Sigma,
    L,
    N,
    approx
)



result = g2d.approximate_snd_double(
    L,
    N,
    approx1
)

# print("Success:", result.result)
# print("Dirac points:\n", approx)

# print("Optimum: \n", approx)
print("Standard: \n", approx1)


chol = np.linalg.cholesky(Sigma)
v = np.diag(chol)
# print("diag: \n", v)


cholapprox =  approx1 @ chol
# print("Moved: \n", cholapprox)

v = var.numpy()[:1]     # shape (1, 2)
vapprox = np.multiply(approx1, v)
print("Mul: \n", vapprox)

parts = []
for v in var.numpy():
    parts.append(np.multiply(approx1, v))
a = np.concatenate(parts, axis=0)

a = torch.tensor(a)
print(a.size())

p_exact = torch.tensor(approx)
p_std = torch.tensor(approx1)

print("batch size: \n", mu.size(dim=0))
mu = torch.repeat_interleave(mu,repeats=L,dim=0)
print(p_std.size())



p_std = p_std.repeat(64,1)
var = torch.repeat_interleave(var, repeats=L,dim=0)


b = torch.mul(p_std, var)


# ---------- Plot the points (3D) ----------
# fig = plt.figure(figsize=(8, 6))
# ax = fig.add_subplot(111, projection="3d")

# ax.scatter(
#     vapprox[:, 0],
#     vapprox[:, 1],
#     vapprox[:, 2],
#     color="tab:green",
#     s=80,
#     marker="x",
#     label="vector (standard normal)",
# )


# ax.scatter(
#     cholapprox[:, 0],
#     cholapprox[:, 1],
#     cholapprox[:, 2],
#     color="tab:blue",
#     s=80,
#     marker="^",
#     label="chol (standard normal)",
# )


# # approx -> points of approximate_double (Gaussian with covariance Sigma)
# ax.scatter(
#     approx[:, 0],
#     approx[:, 1],
#     approx[:, 2],
#     color="tab:red",
#     s=80,
#     marker="o",
#     label="approx (coordinate-based, Sigma)",
# )

# # Reference: the coordinate origin (mu = 0)
# ax.set_title("Comparison of Dirac points: approx vs approx1")
# ax.set_xlabel("dim 0")
# ax.set_ylabel("dim 1")
# ax.set_zlabel("dim 2")
# ax.legend()

# # Ensure equal scaling on all axes so distances/covariances are visually honest
# ax.set_box_aspect((1, 1, 1))

# plt.tight_layout()
# plt.show()


del g2d