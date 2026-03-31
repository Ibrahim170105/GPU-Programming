# Plotting Matrix Size vs Time for CPU, GPU (Naive), and GPU (Tiled)

import matplotlib.pyplot as plt

# Matrix sizes
sizes = [64, 128, 256, 512, 1024]

# Times in milliseconds
cpu_times = [7.64484, 30.636, 158.713, 1099.5, 9364.77]
gpu_naive_times = [0.081248, 0.145824, 0.425888, 1.75056, 7.95286]
gpu_tiled_times = [0.064672, 0.132288, 0.407328, 1.68346, 6.71411]

# Create plot
plt.figure()
plt.plot(sizes, cpu_times, marker='o', label='CPU')
plt.plot(sizes, gpu_naive_times, marker='o', label='GPU Naive')
plt.plot(sizes, gpu_tiled_times, marker='o', label='GPU Tiled')

# Labels and title
plt.xlabel("Matrix Size (N x N)")
plt.ylabel("Time (ms)")
plt.title("Matrix Size vs Execution Time")
plt.legend()

plt.show()
