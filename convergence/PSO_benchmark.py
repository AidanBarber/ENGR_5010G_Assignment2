import numpy as np
import math
import random
import copy
import time
import matplotlib.pyplot as plt


# c1, c2 = 1.4121, 1.121
c1, c2 = 1.70, 1.30
# w = 0.70
w = 0.61
T = 200    # itterations
NP = 25     # population size
D = 2       # dimensions


def rastrigin(X):
    # f(x, y) = 20 + x² + y² – 10 [cos(2π x) + cos(2π y)]
    x, y = X
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * math.pi * x) + np.cos(2 * math.pi * y))


times = []
xs = []
ys = []
convergences = []
convergencesxy = []

for j in range(100):
    tic = time.time()
    # set random seed for reproducibility
    random.seed(j)
    np.random.seed(j)

    stagnation = 0
    convergence = []
    convergencexy = []
    positions = [[random.uniform(-5.12, 5.12) for _ in range(D)]
                 for _ in range(NP)]
    velocities = [[0.0]*D for _ in range(NP)]
    p_best = copy.deepcopy(positions)
    g_best = min(p_best, key=rastrigin)

    for t in range(T):
        last_best = rastrigin(g_best)
        for i in range(NP):
            for d in range(D):
                r1, r2 = random.uniform(0, 1), random.uniform(0, 1)
                velocities[i][d] = (w * velocities[i][d]
                                    + c1 * r1 *
                                    (p_best[i][d] - positions[i][d])
                                    + c2 * r2 * (g_best[d] - positions[i][d]))
                positions[i][d] += velocities[i][d]

            if rastrigin(positions[i]) < rastrigin(p_best[i]):
                p_best[i] = positions[i][:]
                if rastrigin(p_best[i]) < rastrigin(g_best):
                    g_best = p_best[i][:]
        convergence.append(rastrigin(g_best))
        convergencexy.append(g_best)

    toc = time.time()
    x_val, y_val = g_best
    z_val = rastrigin([x_val, y_val])
    print(f"x:{x_val:<25}y:{y_val:<25}z:{z_val:<25}")
    times.append(toc-tic)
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

line_data = np.mean(convergences, axis=0).tolist()
plt.semilogy(line_data)
plt.title("PSO Convergences")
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
np.savetxt('../results/PSO_xs.csv', xs_array, delimiter=',',
           header=seed_headers, comments='')
np.savetxt('../results/PSO_ys.csv', ys_array, delimiter=',',
           header=seed_headers, comments='')
np.savetxt('../results/PSO_zs.csv', zs_array, delimiter=',',
           header=seed_headers, comments='')
