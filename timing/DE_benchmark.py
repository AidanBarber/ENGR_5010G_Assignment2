import numpy as np
import math
import time
import matplotlib.pyplot as plt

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


times = []
xs = []
ys = []
convergences = []

for j in range(100):
    # set random seed for reproducibility
    np.random.seed(j)
    stagnation = 0
    convergence = []
    # initialize
    population = [np.random.uniform(-5.12, 5.12, dimensions)
                  for _ in range(NP)]
    tic = time.time()
    fitness = np.array([rastrigin(ind) for ind in population])
    best_idx = np.argmin(fitness)
    for generation in range(T):
        last_best = rastrigin(population[best_idx])
        for i in range(NP):
            fitness = np.array([rastrigin(ind) for ind in population])
            mutant = mutate(i, population)

            trial = crossover(population[i], mutant)

            trial_fitness = rastrigin(trial)
            if trial_fitness < fitness[i]:
                population[i] = trial
                fitness[i] = trial_fitness

        best_idx = np.argmin(fitness)
        convergence.append(rastrigin(population[best_idx]))

        if min(fitness) == 0:
            break

    toc = time.time()
    convergences.append(convergence)
    best = min(population, key=rastrigin)
    x_val, y_val = best
    z_val = rastrigin([x_val, y_val])
    times.append(toc-tic)
    xs.append(x_val)
    ys.append(y_val)

    print(f"x:{x_val:<25}y:{y_val:<25}z:{z_val:<25}")


print("\ntimes:")
print(80*"=")
print(f"average: {sum(times)/len(times)}")
print(f"min: {min(times)}")
print(f"max: {max(times)}")
print(80*"=")

xys = zip(xs, ys)
zs = list(map(rastrigin, xys))
print("\npostion found:")
print(80*"=")
print(f"average: x:{sum(xs)/len(xs):<25}y:{sum(ys) /
      len(ys):<25}z:{sum(zs)/len(zs)}")
print(f"min:\t x:{min(xs):<25}y:{min(ys):<25}z:{min(zs)}")
print(f"max:\t x:{max(xs):<25}y:{max(ys):<25}z:{max(zs)}")
print(80*"=")

np.savetxt('DE_timing.csv', times, delimiter=',')
