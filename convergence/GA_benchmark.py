import struct
import numpy as np
import math
import random
import copy
import time
import matplotlib.pyplot as plt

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

times = []
xs = []
ys = []
convergences = []
convergencesxy = []

for j in range(100):
    # set random seed for reproducibility
    random.seed(j)
    np.random.seed(j)
    population_float = [np.random.uniform(-5.12, 5.12, 2)
                        for _ in range(NP+1)]

    convergence = []
    convergencexy = []
    population = list(map(encode, population_float))
    tic = time.time()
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
        convergencexy.append(
            decode(population[np.argmin(fitness_values)]))
        population = new_population
        convergence.append(min(fitness_values))

    toc = time.time()

    times.append(toc-tic)
    best = min(list(map(decode, population)), key=rastrigin)
    x_val, y_val = best
    z_val = rastrigin([x_val, y_val])
    print(f"x:{x_val:<25}y:{y_val:<25}z:{z_val:<25}")
    xs.append(x_val)
    ys.append(y_val)
    convergences.append(convergence)
    convergencesxy.append(convergencexy)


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

line_data = np.nanmean(convergences, axis=0).tolist()
print(line_data)
plt.semilogy(line_data)
plt.title("GA Convergences")
plt.xlabel("Itterations")
plt.ylabel("Value")
plt.show()


xs_data = []
ys_data = []
zs_data = []

for run_positions in convergencesxy:
    run_xs = [pos[0] for pos in run_positions]
    run_ys = [pos[1] for pos in run_positions]
    run_zs = [rastrigin(pos) for pos in run_positions]

    xs_data.append(run_xs)
    ys_data.append(run_ys)
    zs_data.append(run_zs)

# Convert to numpy arrays and transpose so iterations are rows, seeds are columns
xs_array = np.array(xs_data).T  # Shape: (200, 100)
ys_array = np.array(ys_data).T  # Shape: (200, 100)
zs_array = np.array(zs_data).T  # Shape: (200, 100)

# Create headers: seed numbers 0-99
seed_headers = ','.join([str(i) for i in range(100)])

# Save CSV files with proper headers
np.savetxt('../results/GA_xs.csv', xs_array, delimiter=',',
           header=seed_headers, comments='')
np.savetxt('../results/GA_ys.csv', ys_array, delimiter=',',
           header=seed_headers, comments='')
np.savetxt('../results/GA_zs.csv', zs_array, delimiter=',',
           header=seed_headers, comments='')
