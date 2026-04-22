import csv
import matplotlib.pyplot as plt
import numpy as np

# Define the new data for global and distributed optimization
global_data = [
    [2, 10, 'SUCCESS'],
    [3, 10, 'SUCCESS'],
    [4, 9, 'SUCCESS'],
    [5, 8, 'SUCCESS'],
    [6, 8, 'SUCCESS'],
    [7, 7, 'SUCCESS'],
    [8, 6, 'SUCCESS'],
    [9, 4, 'SUCCESS'],
    [10, 3, 'SUCCESS']
]

distributed_data = [
    [2, 8, 'SUCCESS'],
    [3, 8, 'SUCCESS'],
    [4, 7, 'SUCCESS'],
    [5, 6, 'SUCCESS'],
    [6, 5, 'SUCCESS'],
    [7, 5, 'SUCCESS'],
    [8, 5, 'SUCCESS'],
    [9, 4, 'SUCCESS'],
    [10, 3, 'SUCCESS']
]

GEMM_data = [
    [2, 8, 'SUCCESS'],
    [3, 7, 'SUCCESS'],
    [4, 6, 'SUCCESS'],
    [5, 5, 'SUCCESS'],
    [6, 5, 'SUCCESS'],
    [7, 4, 'SUCCESS'],
    [8, 4, 'SUCCESS'],
    [9, 3, 'SUCCESS'],
    [10, 2, 'SUCCESS']
]

# Define the new CSV file path for global optimization
global_csv_file_path = 'success_granularity_density_global.csv'
# Define the new CSV file path for distributed optimization
distributed_csv_file_path = 'success_granularity_density_distributed.csv'

GEMM_csv_file_path = 'success_granularity_density_global_GEMM.csv'

# Write the global data to the CSV file
with open(global_csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Granularity", "Density", "Global Optimization Status"])
    writer.writerows(global_data)

# Write the distributed data to the CSV file
with open(distributed_csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Granularity", "Density", "Distributed Optimization Status"])
    writer.writerows(distributed_data)

with open(GEMM_csv_file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Granularity", "Density", "GEMM Optimization Status"])
    writer.writerows(GEMM_data)

# Function to plot feasibility with granularity and density, including a dashed fill under the lines
def plot_success_granularity_density(global_file_path, distributed_file_path, GEMM_file_path):
    global_granularities, global_densities = [], []
    distributed_granularities, distributed_densities = [], []
    GEMM_granularities, GEMM_densities = [], []

    # Read the global optimization CSV file
    with open(global_file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            granularity = int(row[0])
            density = float(row[1])
            global_granularities.append(granularity)
            global_densities.append(density)

    # Read the distributed optimization CSV file
    with open(distributed_file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            granularity = int(row[0])
            density = float(row[1])
            distributed_granularities.append(granularity)
            distributed_densities.append(density)

    # Read the GEMM optimization CSV file
    with open(GEMM_file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            granularity = int(row[0])
            density = float(row[1])
            GEMM_granularities.append(granularity)
            GEMM_densities.append(density)

    # Convert lists to numpy arrays for easier plotting
    global_granularities, global_densities = np.array(global_granularities), np.array(global_densities)
    distributed_granularities, distributed_densities = np.array(distributed_granularities), np.array(distributed_densities)
    GEMM_granularities, GEMM_densities = np.array(GEMM_granularities), np.array(GEMM_densities)

    # Plot the lines
    plt.figure(figsize=(10, 6))
    plt.plot(global_granularities, global_densities, marker='o', linestyle='-', color='blue', label='Global Optimization')
    plt.plot(distributed_granularities, distributed_densities, marker='o', linestyle='-', color='green', label='Distributed Optimization')
    plt.plot(GEMM_granularities, GEMM_densities, marker='o', linestyle='-', color='red', label='GEMM Optimization')

    # Fill area under the lines with dashed patterns
    plt.fill_between(global_granularities, global_densities, color='blue', alpha=0.2, hatch='//', edgecolor='red', linestyle='dashed')
    plt.fill_between(distributed_granularities, distributed_densities, color='green', alpha=0.2, hatch='\\', edgecolor='blue', linestyle='dashed')
    plt.fill_between(GEMM_granularities, GEMM_densities, color='red', alpha=0.2, hatch='..', edgecolor='green', linestyle='dashed')

    # Adding labels and title
    plt.xlabel('Granularity', fontsize=20)
    plt.ylabel('Density', fontsize=20)
    
    # Adding grid and legend
    plt.grid(True)
    plt.legend(loc='upper right', fontsize=20)

    # Save the plot
    plt.tight_layout()
    plt.savefig('success_granularity_density_plot_new.png')
    plt.show()


# Plot using the new CSV files
plot_success_granularity_density(global_csv_file_path, distributed_csv_file_path, GEMM_csv_file_path)
