import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar
from scipy.linalg import eigh
import time

# ============================
# 1. PINN MODEL
# ============================

start = time.time()
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        n = 50
        self.net = nn.Sequential(
            nn.Linear(1, n),
            nn.Tanh(),
            nn.Linear(n, n),
            nn.Tanh(),
            nn.Linear(n, 2)
        )
        self.epsilon = nn.Parameter(torch.tensor([1.0]))

    def forward(self, x):
        out = self.net(x)
        psi = out[:, 0:1]
        phi = out[:, 1:2]
        return psi, phi


def derivatives(x, model):
    x.requires_grad_(True)
    psi, phi = model(x)
    dpsi = torch.autograd.grad(psi, x, torch.ones_like(psi), create_graph=True)[0]
    d2psi = torch.autograd.grad(dpsi, x, torch.ones_like(dpsi), create_graph=True)[0]
    dphi = torch.autograd.grad(phi, x, torch.ones_like(phi), create_graph=True)[0]
    d2phi = torch.autograd.grad(dphi, x, torch.ones_like(dphi), create_graph=True)[0]
    return psi, phi, dpsi, d2psi, dphi, d2phi


def residual(x, model):
    psi, phi, dpsi, d2psi, dphi, d2phi = derivatives(x, model)
    eq1 = d2psi - (phi - model.epsilon) * psi
    eq2 = d2phi - psi ** 2
    return eq1, eq2


def loss_fn(model, x_collocation, x_bc):
    eq1, eq2 = residual(x_collocation, model)
    loss_ode = torch.mean(eq1**2) + torch.mean(eq2**2)
    psi_bc, phi_bc = model(x_bc)
    dpsi_bc = torch.autograd.grad(psi_bc, x_bc, torch.ones_like(psi_bc), create_graph=True)[0]
    dphi_bc = torch.autograd.grad(phi_bc, x_bc, torch.ones_like(phi_bc), create_graph=True)[0]
    loss_bc = ((psi_bc - 1) ** 2 + (dpsi_bc - 0) ** 2 + (phi_bc - 0) ** 2 + (dphi_bc - 0) ** 2)
    return loss_ode + 10*loss_bc


# ============================
# 2. TRAIN PINN
# ============================

model = PINN()
optimizer = optim.Adam(model.parameters(), lr=0.001)
x_colloc = torch.rand(2000, 1) * 5   # [0,5]
x_bc = torch.tensor([[0.0]], requires_grad=True)

loss_history = []
solutions = []
for epoch in range(10000):
    optimizer.zero_grad()
    loss = loss_fn(model, x_colloc, x_bc)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

    if epoch % 10 == 0:
        x_plot = torch.linspace(0, 5, 200).view(-1, 1)
        psi_plot, _ = model(x_plot)
        solutions.append((epoch, x_plot.detach().numpy(), psi_plot.detach().numpy()))

# ============================
# 3. PINN PREDICTION
# ============================

x_plot = torch.linspace(0, 5, 200).view(-1,1)
psi_pred, phi_pred = model(x_plot)
psi_pred = psi_pred.detach().numpy()

t_pinn = time.time() - start


# ============================
# 4. SHOOTING METHOD (ALL STATES)
# ============================

start = time.time()

def shoot_pssg(x, Y, epsilon):
    """
    Self-gravitating Schrödinger system.

    Y = [psi, dpsi, phi, dphi]
    """
    psi, dpsi, phi, dphi = Y
    d2psi = (phi - epsilon) * psi
    d2phi = psi**2
    return [dpsi, d2psi, dphi, d2phi]


# Choose initial conditions based on parity
def initial_conditions(parity="even"):
    if parity == "even":
        return [1.0, 0.0, 0.0, 0.0]      # psi(0)=1, psi'(0)=0
    elif parity == "odd":
        return [0.0, 1.0, 0.0, 0.0]      # psi(0)=0, psi'(0)=1
    else:
        raise ValueError("Parity must be 'even' or 'odd'")


# Stop integration if the wavefunction becomes excessively large
MAX_AMPLITUDE = 1e4

def runaway_event(x, Y):
    return MAX_AMPLITUDE - abs(Y[0])

runaway_event.terminal = True
runaway_event.direction = -1


# Integrate the system for a trial eigenvalue
# (xmax = 10: the excited states extend further out than the ground state)
def solve_profile(epsilon, xmax=10.0, parity="even", rtol=1e-10, atol=1e-12):
    sol = solve_ivp(
        lambda x, Y: shoot_pssg(x, Y, epsilon),
        (0, xmax),
        initial_conditions(parity),
        t_eval=np.linspace(0, xmax, 1001),
        rtol=rtol,
        atol=atol,
        max_step=0.02,
        events=runaway_event
    )
    return sol


# Shooting residual: approximate psi(infinity) = 0
def residual_pssg(epsilon, xmax=10.0, parity="even"):
    sol = solve_profile(epsilon, xmax, parity)
    if not sol.success:
        raise RuntimeError(sol.message)
    # Last calculated value; if runaway occurs, its sign is kept
    return sol.y[0, -1]


# Scan epsilon and refine EVERY sign change, not just the first one.
# psi(xmax) changes sign exactly when epsilon passes an eigenvalue.
def find_eigenvalues(parity="even", n_states=2, xmax=10.0,
                     eps_range=(0.1, 4.0), n_grid=200):

    eps_grid = np.linspace(*eps_range, n_grid)
    res = [residual_pssg(e, xmax, parity) for e in eps_grid]

    roots = []
    for i in range(n_grid - 1):
        if res[i] * res[i+1] < 0:
            root = root_scalar(
                lambda eps: residual_pssg(eps, xmax, parity),
                bracket=(eps_grid[i], eps_grid[i+1]),
                method="brentq",
                xtol=1e-13,
                rtol=1e-13
            )
            if not root.converged:
                raise RuntimeError("Eigenvalue search did not converge.")
            roots.append(root.root)
            if len(roots) == n_states:
                break

    if len(roots) < n_states:
        raise RuntimeError(
            f"Found only {len(roots)} {parity} eigenvalue(s). "
            "Try widening eps_range or increasing xmax."
        )
    return roots


def find_ground_state(xmax=10.0):
    return find_eigenvalues("even", 1, xmax)[0]


# Reflect the half-solution onto s < 0 using its parity
def reflect(x, psi, parity):
    sign = 1.0 if parity == "even" else -1.0
    x_full = np.concatenate([-x[:0:-1], x])
    psi_full = np.concatenate([sign * psi[:0:-1], psi])
    return x_full, psi_full


# Find the first two even and first two odd states
states = []
for parity in ["even", "odd"]:
    for k, eps in enumerate(find_eigenvalues(parity, n_states=2)):
        sol = solve_profile(eps, parity=parity)
        if sol.t[-1] < 10.0:
            raise RuntimeError(f"{parity} state {k} terminated early.")
        # phi'(s) = integral_0^s psi^2, so A = 2 * phi'(xmax) (both halves)
        A = 2 * sol.y[3, -1]
        x_full, psi_full = reflect(sol.t, sol.y[0], parity)
        states.append({"parity": parity, "k": k, "eps": eps, "A": A,
                       "x": x_full, "psi": psi_full})

# Order by node count: even0 (0 nodes), odd0 (1), even1 (2), odd1 (3)
states.sort(key=lambda st: 2 * st["k"] + (st["parity"] == "odd"))

print("\n n  parity   epsilon_n       A_n        epsilon_n / A_n^(2/3)")
for n, st in enumerate(states):
    st["n"] = n
    print(f" {n}  {st['parity']:5s}  {st['eps']:.8f}  {st['A']:.6f}   {st['eps']/st['A']**(2/3):.5f}")

shoot_eps = states[0]["eps"]                          # ground state
x_shoot_full, psi_shoot = states[0]["x"], states[0]["psi"]

t_shoot = time.time() - start


# ============================
# 5. PLOTTING
# ============================

# All four states, laid out like LeBohec's Figure 2
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for ax, st in zip(axes.flat, states):
    ax.plot(st["x"], st["psi"], 'g-', label="Shooting")
    if st["n"] == 0:
        ax.plot(x_plot.numpy().flatten(), psi_pred.flatten(), 'b--', label="PINN")
    ax.axhline(0, color='k', linewidth=0.5)
    ax.set_xlim(0, 10)
    ax.set_xlabel("s")
    ax.set_ylabel(r"$\psi(s)$")
    ax.set_title(f"n = {st['n']} ({st['parity']}),  "
                 rf"$\epsilon$ = {st['eps']:.5f}")
    ax.grid()
    ax.legend()
plt.tight_layout()

# Normalized wavefunctions on one plot (psi / sqrt(A), full line)
plt.figure(figsize=(9, 5))
for st in states:
    plt.plot(st["x"], st["psi"] / np.sqrt(st["A"]),
             label=f"n = {st['n']} ({st['parity']})")
plt.axhline(0, color='k', linewidth=0.5)
plt.xlim(-10, 10)
plt.xlabel("s")
plt.ylabel(r"$\psi(s)/\sqrt{A}$")
plt.title("Normalized PSSG eigenstates (shooting)")
plt.legend()
plt.grid()
plt.tight_layout()

# PINN training loss
plt.figure()
plt.semilogy(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("PINN Training Loss")
plt.grid()
plt.tight_layout()
plt.show()

# ============================
# 6. PERFORMANCE
# ============================

print(f"PINN time: {t_pinn:.2f}s")
print(f"Shooting time: {t_shoot:.2f}s")

# ============================
# 7. VERIFICATION
# ============================

error_eps = abs(model.epsilon.item() - shoot_eps)
print(f"Absolute error in ε: {error_eps:.6e}")

# ============================
# 8. PINN CONVERGENCE STUDY
# ============================

Ns = [500, 1000, 2000, 4000]
errors_pinn = []
times_pinn = []

for N in Ns:
    start = time.time()
    temp_model = PINN()
    opt = optim.Adam(temp_model.parameters(), lr=1e-3)
    x_colloc = torch.rand(N,1)*5
    x_bc = torch.tensor([[0.0]], requires_grad=True)
    for _ in range(5000):  # shorter training for study
        opt.zero_grad()
        loss = loss_fn(temp_model, x_colloc, x_bc)
        loss.backward()
        opt.step()
    elapsed = time.time() - start
    err = abs(temp_model.epsilon.item() - shoot_eps)
    errors_pinn.append(err)
    times_pinn.append(elapsed)
plt.figure()
plt.plot(Ns, errors_pinn, 'o-')
plt.xlabel("Collocation Points")
plt.ylabel("Error in ε")
plt.title("PINN Convergence")
plt.grid()
plt.tight_layout()


# ============================
# 9. DOMAIN DEPENDENCE
# ============================

xmax_values = [5, 6, 8, 10, 12]   # ground state
epsilon_values = []

for xmax in xmax_values:

    eps = find_ground_state(xmax=xmax)
    epsilon_values.append(eps)

    print(
        f"xmax = {xmax:2d}, "
        f"epsilon = {eps:.10f}"
    )

plt.figure(figsize=(7,5))

plt.plot(
    xmax_values,
    epsilon_values,
    'o-'
)

plt.xlabel(r"$x_{\max}$")
plt.ylabel(r"$\epsilon$")
plt.title("Shooting Eigenvalue: Domain Dependence")
plt.grid()
plt.tight_layout()
plt.show()


# ============================
# 10. NUMERICAL ARTIFACT
# ============================

x_pinn_full = np.linspace(-5, 5, 400)
psi_pinn_full = np.interp(x_pinn_full, np.concatenate([-x_plot.numpy().flatten()[1:][::-1], x_plot.numpy().flatten()]), np.concatenate([psi_pred.flatten()[1:][::-1], psi_pred.flatten()]))
psi_shoot_interp = np.interp(x_pinn_full, x_shoot_full, psi_shoot)

diff = psi_pinn_full - psi_shoot_interp

plt.figure(figsize=(10,4))
plt.plot(x_pinn_full, diff, 'r-', linewidth=1)
plt.axhline(0, color='k', linestyle='--')
plt.xlabel('s')
plt.ylabel('PINN - Shooting')
plt.title('Numerical Artifact: Residual Error (Ground State)')
plt.grid(True)
plt.xlim(-5,5)

plt.figure(figsize=(10,4))
mask = np.abs(x_pinn_full) > 4
plt.plot(x_pinn_full[mask], diff[mask], 'r-', linewidth=1)
plt.axhline(0, color='k', linestyle='--')
plt.xlabel('s')
plt.ylabel('PINN - Shooting')
plt.title('Artifact Zoom: Tail Region (|s|>4)')
plt.grid(True)

max_artifact = np.max(np.abs(diff))
print(f"Maximum absolute artifact (difference) = {max_artifact:.2e}")

# ============================
# 11. PERFORMANCE: COST vs ACCURACY
# ============================

plt.figure()
plt.plot(times_pinn, errors_pinn, 'o-')
plt.xlabel("Training Time (s)")
plt.ylabel("Error in ε")
plt.title("PINN Cost vs Accuracy")
plt.grid()
plt.tight_layout()
plt.show()

# from matplotlib.animation import FuncAnimation
# plt.rcParams['animation.ffmpeg_path'] = r"C:\Users\ylhon\ffmpeg-master-latest-win64-gpl\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.exe"
#
# fig, ax = plt.subplots()
# line, = ax.plot([], [], lw=2, label="PINN")
# ax.plot(x_shoot_full, psi_shoot, 'k--', label="Numerical")
#
# ax.set_xlim(0, 5)
# ax.set_ylim(-0.5, 1.5)
# ax.set_xlabel("x")
# ax.set_ylabel("y")
# ax.legend()
#
# def init():
#     line.set_data([], [])
#     return line,
#
# def update(frame):
#     epoch, x_plot, psi_plot = solutions[frame]
#     line.set_data(x_plot, psi_plot)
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
# ani.save("PINN PSSG.mp4", fps=100, dpi=100)

