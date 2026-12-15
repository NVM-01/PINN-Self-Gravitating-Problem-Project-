import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar
from scipy.linalg import eigh

# ============================
# 1. PINN MODEL
# ============================

# class PINN(nn.Module):
#     def __init__(self):
#         super(PINN, self).__init__()
#         n = 50
#         self.net = nn.Sequential(
#             nn.Linear(1, n),
#             nn.Tanh(),
#             nn.Linear(n, n),
#             nn.Tanh(),
#             nn.Linear(n, 1)
#         )
#         self.epsilon = nn.Parameter(torch.tensor([1.0]))
#
#     def forward(self, x):
#         return self.net(x)
#
#
# def derivatives(x, model):
#     x.requires_grad_(True)
#     y = model(x)
#
#     dy = torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]
#     d2y = torch.autograd.grad(dy, x, torch.ones_like(dy), create_graph=True)[0]
#
#     return y, dy, d2y
#
#
# def residual(x, model):
#     y, dy, d2y = derivatives(x, model)
#     return d2y - x**2 * y + model.epsilon * y
#
#
# def loss_fn(model, x_collocation, x_bc):
#     # ODE residual
#     res = residual(x_collocation, model)
#     loss_ode = torch.mean(res**2)
#
#     # Boundary condition ψ(0)=1, ψ'(0)=0
#     y_bc = model(x_bc)
#     dy_bc = torch.autograd.grad(y_bc, x_bc, torch.ones_like(y_bc), create_graph=True)[0]
#     loss_bc = (y_bc - 1)**2 + (dy_bc - 0)**2
#
#     return loss_ode + 10*loss_bc
#
#
# # ============================
# # 2. TRAIN PINN
# # ============================
#
# model = PINN()
# optimizer = optim.Adam(model.parameters(), lr=0.001)
#
# # Collocation points
# x_colloc = torch.rand(2000, 1) * 10 - 5  # [-5,5]
# x_bc = torch.tensor([[0.0]], requires_grad=True)
#
# loss_history = []
# solutions = []
# for epoch in range(10000):
#     optimizer.zero_grad()
#     loss = loss_fn(model, x_colloc, x_bc)
#     loss.backward()
#     optimizer.step()
#
#     loss_history.append(loss.item())
#
#     if epoch % 10 == 0: x_plot = torch.linspace(-5, 5, 200).view(-1,1)
#     y_plot = model(x_plot).detach().numpy()
#     solutions.append((epoch, x_plot.numpy(), y_plot))


# ============================
# 3. EXACT SOLUTION
# ============================

def exact_solution(x):
    return np.exp(-x**2 / 2)


# ============================
# 4. SHOOTING METHOD
# ============================

def shoot_ode(x, y, eps):
    return [y[1], (x**2 - eps) * y[0]]

def residual_at_inf(eps, xmax=8.0):
    sol = solve_ivp(lambda x, y: shoot_ode(x, y, eps),
                    (0, xmax), [1.0, 0.0],
                    t_eval=[xmax], rtol=1e-8)
    return sol.y[0, -1]

# Solve for eigenvalue
sol_root = root_scalar(residual_at_inf, bracket=[0.8, 1.2], method='brentq')
shoot_eps = sol_root.root

# Solve full wavefunction
x_shoot = np.linspace(0, 8, 400)
sol = solve_ivp(lambda x, y: shoot_ode(x, y, shoot_eps),
                (0, 8), [1.0, 0.0], t_eval=x_shoot,
                rtol=1e-10, atol=1e-12)
psi_pos = sol.y[0].copy()

k = np.argmin(np.abs(psi_pos))   # where the tail bottoms out
psi_pos[k:] = 0.0                # everything past here is numerical junk.
psi_shoot = np.concatenate([psi_pos[:0:-1], psi_pos])
x_shoot_full = np.concatenate([-x_shoot[:0:-1], x_shoot])

# ============================
# 4. SHOOTING METHOD b
# ============================
def shoot_ode1(x, y, eps):
    return [y[1], (x**2 - eps) * y[0]]

def residual_at_zero(eps, xmax=8.0):
    sol = solve_ivp(lambda x, y: shoot_ode1(x, y, eps),
                    (xmax, 0), [0.0, -1e-10],
                    t_eval=[0], rtol=1e-8)
    return sol.y[1, -1]

sol_root1 = root_scalar(residual_at_zero, bracket=[0.8, 1.2], method='brentq')
shoot_eps1 = sol_root1.root

x_shoot1 = np.linspace(8, 0, 400)
sol1 = solve_ivp(lambda x, y: shoot_ode1(x, y, shoot_eps1),
                (8, 0), [0.0, -1e-10], t_eval=x_shoot1)

psi_pos1 = sol1.y[0][::-1]
x_shoot1 = x_shoot1[::-1]
psi_pos1 = psi_pos1 / psi_pos1[0]

psi_shoot1 = np.concatenate([psi_pos1[:0:-1], psi_pos1])
x_shoot_full1 = np.concatenate([-x_shoot1[:0:-1], x_shoot1])

# ============================
# 5. SPECTRAL METHOD (Failed)
# ============================

# def cheb_deriv_matrix(N):
#     x = np.cos(np.pi * np.arange(N + 1) / N)
#     c = np.ones(N + 1)
#     c[0] = c[-1] = 2
#     c *= (-1)**np.arange(N + 1)
#
#     X = np.tile(x, (N + 1, 1))
#     dX = X - X.T
#
#     D = (np.outer(c, 1/c) / (dX + np.eye(N + 1)))
#     D -= np.diag(np.sum(D, axis=1))
#     return D, x
#
#
# L = 5.0
# N = 50
#
# D, xi = cheb_deriv_matrix(N)
# x_cheb = L * xi
#
# D1 = D / L
# D2 = D1 @ D1
#
# # Interior points (Dirichlet BC ψ=0 at boundaries)
# x_interior = x_cheb[1:-1]
# D2_int = D2[1:-1, 1:-1]
# V_int = np.diag(x_interior**2)
#
# H = -D2_int + V_int
#
# eigvals, eigvecs = eigh(H)
#
# spec_eps = eigvals[0]
# psi_spectral = eigvecs[:, 0]
#
# # Normalize
# psi_spectral /= np.linalg.norm(psi_spectral)
#
# # Fix sign (positive at center)
# if psi_spectral[np.argmin(np.abs(x_interior))] < 0:
#     psi_spectral *= -1


# ============================
# 6. PINN PREDICTION
# ============================

x_plot = torch.linspace(-8, 8, 200).view(-1,1)
# y_pinn = model(x_plot).detach().numpy()
y_exact = exact_solution(x_plot.numpy())

# print(f"PINN ε       = {model.epsilon.item():.6f}")
print(f"Shooting ε   = {shoot_eps:.6f}")
# print(f"Spectral ε   = {spec_eps:.6f}")


# ============================
# 7. PLOTTING
# ============================

plt.figure(figsize=(12,6))

plt.subplot(1,2,1)
# plt.plot(x_plot.numpy(), y_pinn, label="PINN")
plt.plot(x_plot.numpy(), y_exact, 'k-', label="Exact")
plt.plot(x_shoot_full, psi_shoot + 0.1, 'g--', label=f"fixed Shooting ({shoot_eps:.4f})")
plt.plot(x_shoot_full1, psi_shoot1 - 0.1, 'b--', label=f"rev Shooting ({shoot_eps:.4f})")
# plt.plot(x_interior, psi_spectral, 'r-.', label=f"Spectral ({spec_eps:.4f})")

plt.xlabel("x")
plt.ylabel("ψ(x)")
plt.xlim(-8, 8)
plt.ylim(min(y_exact)-0.5, max(y_exact)+0.5)
plt.title("Solution Comparison")
plt.legend()
plt.grid()

# plt.subplot(1,2,2)
# plt.semilogy(loss_history)
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("PINN Training Loss")
# plt.grid()

plt.tight_layout()
plt.show()

# from matplotlib.animation import FuncAnimation
# plt.rcParams['animation.ffmpeg_path'] = r"C:\Users\ylhon\ffmpeg-master-latest-win64-gpl\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"
#
# fig, ax = plt.subplots()
# line, = ax.plot([], [], lw=2, label="PINN")
# ax.plot(x_plot.numpy(), y_exact, 'k--', label="Numerical")
#
# ax.set_xlim(-5, 5)
# ax.set_ylim(min(y_exact)-0.5, max(y_exact)+0.5)
# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.legend()
#
# def init():
#     line.set_data([], [])
#     return line,
#
# def update(frame):
#     epoch, x_plot, y_plot = solutions[frame]
#     line.set_data(x_plot, y_plot)
#     ax.set_title(f"Epoch = {epoch}")
#     return line,
#
# ani = FuncAnimation(
#     fig,
#     update,
#     frames=len(solutions),
#     init_func=init,
#     blit=True
# )
#
# ani.save("PINN SHO.mp4", fps=100, dpi=100)
