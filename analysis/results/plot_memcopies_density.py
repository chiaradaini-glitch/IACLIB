import csv
import matplotlib.pyplot as plt
import numpy as np

def normalize(data, global_min, global_max):
    # Normalize the data using global min and max
    return [(x - global_min) / (global_max - global_min) if x is not None else None for x in data]

def read_and_transform_csv(input_file, output_file):
    densities = []
    dist_opt_times = []
    dist_inter_times = []
    global_opt_times = []
    dist_opt_statuses = []
    dist_inter_statuses = []
    global_opt_statuses = []

    with open(input_file, mode='r') as infile:
        csv_reader = csv.reader(infile)
        header = next(csv_reader)  # Skip header
        for row in csv_reader:
            density = float(row[0])
            dist_opt_status = row[1]
            dist_opt_time = row[2].strip()
            dist_inter_status = row[3]
            dist_inter_time = row[4].strip()
            global_opt_status = row[5]
            global_opt_time = row[6].strip()

            # Convert times to float if they are not empty
            dist_opt_time = float(dist_opt_time) if dist_opt_time else None
            dist_inter_time = float(dist_inter_time) if dist_inter_time else None
            global_opt_time = float(global_opt_time) if global_opt_time else None

            # Append to lists
            densities.append(density)
            dist_opt_times.append(dist_opt_time if dist_opt_status == 'SUCCESS' else None)
            dist_inter_times.append(dist_inter_time if dist_inter_status == 'SUCCESS' else None)
            global_opt_times.append(global_opt_time if global_opt_status == 'SUCCESS' else None)
            dist_opt_statuses.append(dist_opt_status)
            dist_inter_statuses.append(dist_inter_status)
            global_opt_statuses.append(global_opt_status)

    # Combine all times into a single list to compute global min and max
    all_times = [x for x in dist_opt_times if x is not None] + \
                [x for x in dist_inter_times if x is not None] + \
                [x for x in global_opt_times if x is not None]
    
    if len(all_times) == 0:
        print("No valid data to normalize. All entries will be None.")
        global_min = 0
        global_max = 1
    else:
        global_min = np.min(all_times)
        global_max = np.max(all_times)
    
    # # Print global min and max values
    # print("Global Minimum value:", global_min)
    # print("Global Maximum value:", global_max)
    
    # Normalize the times using global min and max
    dist_opt_times_normalized = normalize(dist_opt_times, global_min, global_max)
    dist_inter_times_normalized = normalize(dist_inter_times, global_min, global_max)
    global_opt_times_normalized = normalize(global_opt_times, global_min, global_max)

    # Write transformed and normalized data to a new CSV file
    with open(output_file, mode='w', newline='') as outfile:
        csv_writer = csv.writer(outfile)
        csv_writer.writerow(["Density", "DistributedOptimizationTime", "DistributedOptimizationStatus",
                             "DistributedInterDeadlineTime", "DistributedInterDeadlineStatus",
                             "GlobalOptimizationTime", "GlobalOptimizationStatus"])
        for i in range(len(densities)):
            csv_writer.writerow([densities[i],
                                 dist_opt_times_normalized[i] if dist_opt_times[i] is not None else None,
                                 dist_opt_statuses[i],
                                 dist_inter_times_normalized[i] if dist_inter_times[i] is not None else None,
                                 dist_inter_statuses[i],
                                 global_opt_times_normalized[i] if global_opt_times[i] is not None else None,
                                 global_opt_statuses[i]])

def plot_bar_chart(file_path):
    densities = []
    dist_opt_times = []
    dist_inter_times = []
    global_opt_times = []

    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            density = float(row[0])
            dist_opt_time = row[1].strip()
            dist_inter_time = row[3].strip()
            global_opt_time = row[5].strip()

            # Convert times to float if they are not empty
            dist_opt_time = float(dist_opt_time) if dist_opt_time else None
            dist_inter_time = float(dist_inter_time) if dist_inter_time else None
            global_opt_time = float(global_opt_time) if global_opt_time else None
            
            densities.append(int(density))
            dist_opt_times.append(dist_opt_time)
            dist_inter_times.append(dist_inter_time)
            global_opt_times.append(global_opt_time)
    
    # Prepare data for plotting
    bar_width = 0.15  # Reduced bar width
    index = np.arange(len(densities))

    fig, ax = plt.subplots(figsize=(18, 9))
    
    # Filter out None values for plotting
    dist_opt_times_clean = [time if time is not None else 0 for time in dist_opt_times]
    dist_inter_times_clean = [time if time is not None else 0 for time in dist_inter_times]
    global_opt_times_clean = [time if time is not None else 0 for time in global_opt_times]

    bars1 = ax.bar(index - bar_width, dist_opt_times_clean, bar_width, label='Distributed Optimization with minimisation of execution times', color='b')
    bars2 = ax.bar(index, dist_inter_times_clean, bar_width, label='Distributed Optimization with intermediate deadlines', color='g')
    bars3 = ax.bar(index + bar_width, global_opt_times_clean, bar_width, label='Global Optimization', color='r')

    # Set larger fonts for labels and title
    ax.set_xlabel('Density', fontsize=20)
    ax.set_ylabel('Nomalized number of memory copies', fontsize=20)
    ax.set_xticks(index)
    ax.set_xticklabels(densities, fontsize=20)
    ax.legend(fontsize=20)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='y', labelsize=20)
    # ax.set_title('Normalized Execution Time vs Density for Different Optimization Techniques, LeNet-5', fontsize=24)

    plt.tight_layout()
    plt.savefig('LeNet5_execution_times_plot_density_normalized.png')
    plt.show()

if __name__ == "__main__":
    input_csv = 'LeNet5_execution_times_density_c.csv'
    transformed_csv = 'transformed_LeNet5_execution_times_density_c.csv'

    # Transform data and write to a new CSV file
    read_and_transform_csv(input_csv, transformed_csv)
    
    # Plot the normalized data
    plot_bar_chart(transformed_csv)
