import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# ---------------------------------------------------------
# 0. Style: one accent color + neutrals
# ---------------------------------------------------------
ACCENT = "#257de0"      # active dendrite neuron / class 1
BASELINE = "#7a7a7a"    # point neuron
INK = "#191919"         # text, outlines, class 0 markers
MUTED = "#666666"       # secondary text
GRID = "#e6e6e6"
REGION_0 = "#f2f2f2"    # predicted class 0
REGION_1 = "#dbe9fa"    # predicted class 1 (pale accent)

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ---------------------------------------------------------
# 1. Model Definitions
# ---------------------------------------------------------
class PointNeuronXOR(nn.Module):
    """Point neuron: weighted sum of inputs followed by a single sigmoid."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 1)

    def forward(self, x):
        return torch.sigmoid(self.fc(x))


class ContinuousActiveDendriteXOR(nn.Module):
    """Two-stage active dendrite neuron (N sigmoidal branches + somatic readout)."""
    def __init__(self, in_features=2, num_branches=8, slope=1.0):
        super().__init__()
        # Stage 1: active dendritic branches
        self.w_dend = nn.Parameter(torch.randn(num_branches, in_features) * 0.8)
        self.bias_dend = nn.Parameter(torch.randn(num_branches) * 0.2)
        self.slope = slope
        # Stage 2: somatic integration
        self.w_soma = nn.Parameter(torch.randn(1, num_branches) * 0.8)
        self.bias_soma = nn.Parameter(torch.randn(1) * 0.2)

    def forward(self, x):
        v_dend = x @ self.w_dend.T + self.bias_dend
        d_active = torch.sigmoid(self.slope * v_dend)
        v_soma = d_active @ self.w_soma.T + self.bias_soma
        return torch.sigmoid(v_soma)


# ---------------------------------------------------------
# 2. Benchmark: 20 random initializations per model
# ---------------------------------------------------------
X_xor = torch.tensor([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
Y_xor = torch.tensor([[0.], [1.], [1.], [0.]])

num_seeds = 20
num_epochs = 300
lr = 0.05
loss_fn = nn.BCELoss()


def accuracy(model):
    with torch.no_grad():
        return ((model(X_xor) >= 0.5).float() == Y_xor).float().mean().item()


def train(model, seed_accs):
    opt = optim.Adam(model.parameters(), lr=lr)
    for e in range(num_epochs):
        opt.zero_grad()
        loss = loss_fn(model(X_xor), Y_xor)
        loss.backward()
        opt.step()
        seed_accs[e] = accuracy(model)  # accuracy after this update
    return model


point_accs = np.zeros((num_seeds, num_epochs))
dendrite_accs = np.zeros((num_seeds, num_epochs))
point_models, dendrite_models = [], []

for seed in range(num_seeds):
    torch.manual_seed(seed)
    point_models.append(train(PointNeuronXOR(), point_accs[seed]))

    torch.manual_seed(seed + 100)
    dendrite_models.append(
        train(ContinuousActiveDendriteXOR(num_branches=8, slope=1.0), dendrite_accs[seed]))

point_final = point_accs[:, -1]
dendrite_final = dendrite_accs[:, -1]
point_solved = int((point_final == 1.0).sum())
dendrite_solved = int((dendrite_final == 1.0).sum())

# Show the best run of each model (highest final accuracy; first seed on ties)
p_idx = int(np.argmax(point_final))
d_idx = int(np.argmax(dendrite_final))
show_point = point_models[p_idx]
show_dendrite = dendrite_models[d_idx]

print(f"Point neuron:    best {point_final.max():.0%}, "
      f"mean {point_final.mean():.0%}, solved {point_solved}/{num_seeds}")
print(f"Dendrite neuron: best {dendrite_final.max():.0%}, "
      f"mean {dendrite_final.mean():.0%}, solved {dendrite_solved}/{num_seeds}")

# ---------------------------------------------------------
# 3. Figure: decision boundaries + convergence
# ---------------------------------------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained",
                                    gridspec_kw={"width_ratios": [1, 1, 1.5]})

gx1, gx2 = np.meshgrid(np.linspace(-0.25, 1.25, 300), np.linspace(-0.25, 1.25, 300))
grid_pts = torch.tensor(np.c_[gx1.ravel(), gx2.ravel()], dtype=torch.float32)
region_cmap = ListedColormap([REGION_0, REGION_1])


def plot_boundary(ax, model, line_color, title):
    with torch.no_grad():
        z = model(grid_pts).numpy().reshape(gx1.shape)
    # Flat two-region fill: where the model predicts 0 vs 1
    ax.contourf(gx1, gx2, (z >= 0.5).astype(float), levels=[-0.5, 0.5, 1.5],
                cmap=region_cmap)
    # Smooth boundary from the output itself; if the output sits so close to 0.5
    # that matplotlib finds no line (happens with the point neuron), fall back to
    # the edge of the predicted regions so the line always matches the fill.
    cs = ax.contour(gx1, gx2, z, levels=[0.5], colors=line_color, linewidths=2)
    if not any(len(seg) for seg in cs.allsegs[0]):
        cs.remove()
        ax.contour(gx1, gx2, (z >= 0.5).astype(float), levels=[0.5],
                   colors=line_color, linewidths=2)

    for i in range(4):
        x_val, y_val = X_xor[i].tolist()
        target = int(Y_xor[i].item())
        correct = (model(X_xor[i:i + 1]).item() >= 0.5) == target
        if target == 1:
            ax.scatter(x_val, y_val, s=140, color=ACCENT, edgecolors=INK,
                       linewidths=1.2, zorder=5)
        else:
            ax.scatter(x_val, y_val, s=140, color="white", edgecolors=INK,
                       linewidths=1.6, zorder=5)
        mark = "" if correct else "  ✗ misclassified"
        ax.annotate(f"({int(x_val)},{int(y_val)}){mark}", (x_val + 0.05, y_val + 0.06),
                    fontsize=9, color=INK if correct else "#b00020", zorder=6)

    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.set_xlabel("Input x₁")
    ax.set_ylabel("Input x₂")
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, 1.25)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_aspect("equal")


with torch.no_grad():
    p_acc = accuracy(show_point)
    d_acc = accuracy(show_dendrite)

plot_boundary(ax1, show_point, BASELINE,
              f"Point neuron: one straight boundary\nbest run {p_acc:.0%} accuracy")
plot_boundary(ax2, show_dendrite, ACCENT,
              f"Active dendrite neuron (8 branches)\nbest run {d_acc:.0%} accuracy")

# Shared key for the boundary panels
key = [
    plt.Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=ACCENT,
               markeredgecolor=INK, label="target = 1"),
    plt.Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor="white",
               markeredgecolor=INK, label="target = 0"),
    plt.Rectangle((0, 0), 1, 1, color=REGION_1, label="predicted 1"),
    plt.Rectangle((0, 0), 1, 1, color=REGION_0, ec="#cccccc", label="predicted 0"),
]
fig.legend(handles=key, loc="outside lower left", ncol=4, frameon=False, fontsize=9)

# Convergence across seeds
epochs = np.arange(1, num_epochs + 1)
mean_p, std_p = point_accs.mean(0) * 100, point_accs.std(0) * 100
mean_d, std_d = dendrite_accs.mean(0) * 100, dendrite_accs.std(0) * 100

ax3.axhline(75, color=MUTED, lw=1, ls=":", zorder=1)
ax3.text(1.01, 75, "linear\nceiling", transform=ax3.get_yaxis_transform(),
         ha="left", va="center", fontsize=8.5, color=MUTED)
ax3.axhline(50, color=GRID, lw=1, zorder=0)
ax3.text(1.01, 50, "chance", transform=ax3.get_yaxis_transform(),
         ha="left", va="center", fontsize=8.5, color=MUTED)

ax3.fill_between(epochs, np.clip(mean_p - std_p, 0, 100), np.clip(mean_p + std_p, 0, 100),
                 color=BASELINE, alpha=0.15, lw=0)
ax3.plot(epochs, mean_p, color=BASELINE, lw=2, ls="--",
         label=f"Point neuron ({point_solved}/{num_seeds} seeds solve XOR)")
ax3.fill_between(epochs, np.clip(mean_d - std_d, 0, 100), np.clip(mean_d + std_d, 0, 100),
                 color=ACCENT, alpha=0.15, lw=0)
ax3.plot(epochs, mean_d, color=ACCENT, lw=2,
         label=f"Active dendrite ({dendrite_solved}/{num_seeds} seeds solve XOR)")

ax3.set_title(f"Training accuracy, mean ± 1 SD over {num_seeds} seeds",
              fontsize=11, fontweight="bold", loc="left")
ax3.set_xlabel("Training epoch")
ax3.set_ylabel("Accuracy (%)")
ax3.set_ylim(0, 105)
ax3.set_xlim(1, num_epochs)
ax3.set_yticks([0, 25, 50, 75, 100])
ax3.grid(axis="y", color=GRID, lw=0.8)
ax3.set_axisbelow(True)
ax3.legend(loc="lower right", frameon=False, fontsize=9)

fig.suptitle("A single neuron with active dendrites solves XOR; a point neuron cannot",
             fontsize=14, fontweight="bold", color=INK, x=0.01, ha="left")

plt.savefig("xor_decision_boundary_comparison.png", dpi=200, bbox_inches="tight",
            facecolor="white")
print("Saved figure as xor_decision_boundary_comparison.png")