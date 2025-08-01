import numpy as np
import math
import copy
import plotly.graph_objects as go

np.random.seed(42)

NP = 25     # population size
F = 0.5     # mutation factor
CR = 0.5    # crossover rate
T = 200    # itterations


def rastrigin(X):
    # f(x, y) = 20 + x² + y² – 10 [cos(2π x) + cos(2π y)]
    return 20 + sum([(x**2 - 10 * np.cos(2 * math.pi * x)) for x in X])


def mutate(candidate_idx, population):
    candidates = [i for i in range(NP) if i != candidate_idx]
    a, b, c = np.random.choice(candidates, 3, replace=False)

    mutant = population[a] + F * \
        (population[b] - population[c])

    mutant = np.clip(mutant, bounds[:, 0], bounds[:, 1])
    return mutant


def crossover(target, mutant):
    trial = np.copy(target)
    j_rand = np.random.randint(0, dimensions)

    for j in range(dimensions):
        if np.random.rand() < CR or j == j_rand:
            trial[j] = mutant[j]

    return trial


# data
bounds = np.array([(-5.12, 5.12), (-5.12, 5.12)])
dimensions = len(bounds)
x = np.linspace(-5.12, 5.12, 100)
y = np.linspace(-5.12, 5.12, 100)
X, Y = np.meshgrid(x, y)
Z = rastrigin([X, Y])

population = [np.random.uniform(-5.12, 5.12, dimensions)
              for _ in range(NP)]

# Store particle positions at specific iterations
positions_iter1 = copy.deepcopy(population)
positions_iter10 = None
positions_iter100 = None
positions_iter200 = None

for generation in range(T):
    for i in range(NP):
        fitness = np.array([rastrigin(ind) for ind in population])
        mutant = mutate(i, population)

        trial = crossover(population[i], mutant)

        trial_fitness = rastrigin(trial)
        if trial_fitness < fitness[i]:
            population[i] = trial
            fitness[i] = trial_fitness

    best_idx = np.argmin(fitness)

    if generation == 9:  # 10th iteration (0-indexed)
        positions_iter10 = copy.deepcopy(population)
    elif generation == 99:  # 100th iteration (0-indexed)
        positions_iter100 = copy.deepcopy(population)
    elif generation == 199:  # 100th iteration (0-indexed)
        positions_iter200 = copy.deepcopy(population)

best = min(population, key=rastrigin)
x_val, y_val = best
z_val = rastrigin([x_val, y_val])

print(f"x:{x_val}\ny:{y_val}\nz:{z_val}")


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
    'it200'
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
        title='DE Optimization on Rastrigin Function (2D Contour)',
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
    fig.write_image("../images/DE_" + iteration[i] + "_points.svg")

fig.show()
