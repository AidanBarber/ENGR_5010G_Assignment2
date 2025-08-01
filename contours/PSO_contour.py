import numpy as np
import math
import random
import copy
import plotly.graph_objects as go

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

n_particles = 50
dimensions = 2


def rastrigin(X):
    # f(x, y) = 20 + x² + y² – 10 [cos(2π x) + cos(2π y)]
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * math.pi * x) + np.cos(2 * math.pi * y))


# Create data for a smooth surface (using a mathematical function)
x = np.linspace(-5.12, 5.12, 100)
y = np.linspace(-5.12, 5.12, 100)
X, Y = np.meshgrid(x, y)
Z = rastrigin([X, Y])

positions = [[random.uniform(-5.12, 5.12) for _ in range(dimensions)]
             for _ in range(n_particles)]
velocities = [[0.0]*dimensions for _ in range(n_particles)]
p_best = copy.deepcopy(positions)
g_best = min(p_best, key=rastrigin)

# Store particle positions at specific iterations
positions_iter1 = copy.deepcopy(positions)
positions_iter10 = None
positions_iter100 = None
positions_iter1000 = None

c1, c2 = 1.70, 1.30
w = 0.61
T = 200    # itterations
NP = 25     # population size
D = 2       # dimensions

for t in range(T):
    for i in range(n_particles):
        for d in range(dimensions):
            r1, r2 = random.uniform(0, 1), random.uniform(0, 1)
            # w = w_max - (w_max - w_min) * t / T
            velocities[i][d] = (w * velocities[i][d]
                                + c1 * r1 * (p_best[i][d] - positions[i][d])
                                + c2 * r2 * (g_best[d] - positions[i][d]))
            positions[i][d] += velocities[i][d]

        if rastrigin(positions[i]) < rastrigin(p_best[i]):
            p_best[i] = positions[i][:]
            if rastrigin(p_best[i]) < rastrigin(g_best):
                g_best = p_best[i][:]

    # Store positions at specific iterations
    if t == 9:  # 10th iteration (0-indexed)
        positions_iter10 = copy.deepcopy(positions)
    elif t == 99:  # 100th iteration (0-indexed)
        positions_iter100 = copy.deepcopy(positions)
    elif t == 199:  # 200th iteration (0-indexed)
        positions_iter200 = copy.deepcopy(positions)

print(f"x: {g_best[0]}\ny: {g_best[1]}\nz: {rastrigin(g_best):.4f}")

# data
x = np.linspace(-5.12, 5.12, 100)
y = np.linspace(-5.12, 5.12, 100)
X, Y = np.meshgrid(x, y)
Z = rastrigin([X, Y])


positions = [
    positions_iter1,
    positions_iter10,
    positions_iter100,
    positions_iter200
]

colors = [
    'red',
    'yellow',
    'cyan',
    'green',
]

symbols = [
    'circle',
    'triangle-up',
    'square',
    'hexagon',
]

iteration = [
    'it1',
    'it10',
    'it100',
    'it100'
]

titles = [
    'Iteration 1',
    'Iteration 10',
    'Iteration 100',
    'Iteration 200'
]

for i, pos_iter in enumerate(positions):
    fig = go.Figure()

    fig.add_trace(go.Contour(
        x=x, y=y, z=Z,
        colorscale='Viridis',
        showscale=True,
        contours=dict(
            start=Z.min(),
            end=Z.max(),
            size=(Z.max() - Z.min()) / 20
        ),
        name='Rastrigin Function'
    ))

    x_iter = [pos[0] for pos in pos_iter]
    y_iter = [pos[1] for pos in pos_iter]

    fig.add_trace(go.Scatter(
        x=x_iter, y=y_iter,
        mode='markers',
        marker=dict(size=8, color=colors[i], symbol=symbols[i]),
        name=titles[i],
        visible=True
    ))

# Add dropdown menu for iteration selection
    fig.update_layout(
        title='PSO Optimization on Rastrigin Function (2D Contour)',
        xaxis_title='X',
        yaxis_title='Y',
        xaxis=dict(range=[-5.12, 5.12]),
        yaxis=dict(range=[-5.12, 5.12]),
        width=800,
        height=700,
        legend=dict(
            x=1.15,
            y=1,
            xanchor='left',
            yanchor='top'
        )
    )
    fig.write_image("../images/PSO_" + iteration[i] + "_points.svg")

fig.show()
