import struct
import numpy as np
import plotly.graph_objects as go
import math
import random
import copy

gene_length = 64
NP = 25    # population size
CR = 0.7  # crossover rate
PM = 0.1  # probability of mutation
T = 200    # itterations


def encode(f):
    f1, f2 = f
    packed_bytes = struct.pack('!f', f1)
    binary = bin(int.from_bytes(packed_bytes, 'big'))[2:]
    b1 = binary.zfill(32)
    packed_bytes = struct.pack('!f', f2)
    binary = bin(int.from_bytes(packed_bytes, 'big'))[2:]
    b2 = binary.zfill(32)
    return list(b1 + b2)


def decode(chromosome):
    chrom1 = chromosome[:32]   # 32 bits for first float
    chrom2 = chromosome[32:]  # 32 bits for second float

    int_value1 = int("".join(chrom1), 2)
    float_bytes1 = struct.pack('>I', int_value1)
    x = struct.unpack('>f', float_bytes1)[0]

    int_value2 = int("".join(chrom2), 2)
    float_bytes2 = struct.pack('>I', int_value2)
    y = struct.unpack('>f', float_bytes2)[0]

    return x, y


def mutate(child_start):
    child = copy.deepcopy(child_start)
    for bit in range(gene_length):
        if random.random() < PM:
            child[bit] = str(1 - int(child[bit]))

    decode_child = decode(child)
    if np.isnan(decode_child).any() or np.isinf(decode_child).any():
        return child_start
    else:
        return child


def rastrigin(X):
    # f(x, y) = 20 + x² + y² – 10 [cos(2π x) + cos(2π y)]
    return 20 + sum([(x**2 - 10 * np.cos(2 * math.pi * x)) for x in X])


population_float = [np.random.uniform(-5.12, 5.12, 2)
                    for _ in range(NP)]

population = list(map(encode, population_float))


# Store particle positions at specific iterations
positions_iter1 = list(map(decode, population))
positions_iter10 = None
positions_iter20 = None


for generation in range(T):
    fitness_values = [rastrigin(decode(chrom)) for chrom in population]

    def select_parent():
        i, j = random.sample(range(NP), 2)
        # return the fitter individual
        return population[i] if fitness_values[i] < fitness_values[j] else population[j]

    new_population = []
    while len(new_population) < NP:
        # Select parents
        parent1 = select_parent()
        parent2 = select_parent()
        if random.random() < CR:
            cp = random.randint(1, gene_length - 1)
            child1 = np.concat([parent1[:cp],  parent2[cp:]])
            child2 = np.concat([parent2[:cp],  parent1[cp:]])
        else:
            child1, child2 = parent1[:], parent2[:]
        for child in (child1, child2):
            child = mutate(child)
            new_population.append(child)
            if len(new_population) >= NP:
                break
    population = new_population

    if generation == 9:  # 10th iteration (0-indexed)
        positions_iter10 = list(map(decode, population))
    elif generation == 19:  # 20th iteration (0-indexed)
        positions_iter20 = list(map(decode, population))

best = min(list(map(decode, population)), key=rastrigin)
# best_x = decode(best)
print(f"x:{best[0]}\ny:{best[1]}\nz:{rastrigin(best)}")

# data
x = np.linspace(-5.12, 5.12, 100)
y = np.linspace(-5.12, 5.12, 100)
X, Y = np.meshgrid(x, y)
Z = rastrigin([X, Y])

positions = [
    positions_iter1,
    positions_iter10,
    positions_iter20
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
    'it20'
]

titles = [
    'Iteration 1',
    'Iteration 10',
    'Iteration 20'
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
        title='GA Optimization on Rastrigin Function (2D Contour)',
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
    fig.write_image("../images/GA_" + iteration[i] + "_points.svg")

fig.show()
