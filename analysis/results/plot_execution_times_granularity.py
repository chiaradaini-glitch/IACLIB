import csv
import matplotlib.pyplot as plt
import numpy as np

def read_and_transform_csv(input_file, output_file):
    dimensions = []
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
            dimension = int(row[0])
            dist_opt_status = row[1]
            dist_opt_time = row[2].strip()
            global_opt_status = row[3]
            global_opt_time = row[4].strip()

            # Convert times to float if they are not empty
            dist_opt_time = float(dist_opt_time) if dist_opt_time else None
            global_opt_time = float(global_opt_time) if global_opt_time else None

            # Append to lists
            dimensions.append(dimension)
            dist_opt_times.append(dist_opt_time if dist_opt_status == 'SUCCESS' else None)
            global_opt_times.append(global_opt_time if global_opt_status == 'SUCCESS' else None)
            dist_opt_statuses.append(dist_opt_status)
            global_opt_statuses.append(global_opt_status)

    # Write transformed data to a new CSV file
    with open(output_file, mode='w', newline='') as outfile:
        csv_writer = csv.writer(outfile)
        csv_writer.writerow(["Dimension", "DistributedOptimizationTime", "DistributedOptimizationStatus",
                             "GlobalOptimizationTime", "GlobalOptimizationStatus"])
        for i in range(len(dimensions)):
            csv_writer.writerow([dimensions[i], dist_opt_times[i], dist_opt_statuses[i],
                                 global_opt_times[i], global_opt_statuses[i]])
def plot_bar_chart(file_path):
    dimensions = []
    dist_opt_times = []
    global_opt_times = []

    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            dimension = int(row[0])
            dist_opt_time = row[1].strip()
            global_opt_time = row[3].strip()

            # Convert times to float if they are not empty
            dist_opt_time = float(dist_opt_time) if dist_opt_time else None
            global_opt_time = float(global_opt_time) if global_opt_time else None
            
            dimensions.append(dimension)
            dist_opt_times.append(dist_opt_time)
            global_opt_times.append(global_opt_time)
    
    # Prepare data for plotting
    bar_width = 0.15  # Reduced bar width
    index = np.arange(len(dimensions))

    fig, ax = plt.subplots(figsize=(18, 9))
    
    # Filter out None values for plotting
    dist_opt_times_clean = [time if time is not None else 0 for time in dist_opt_times]
    global_opt_times_clean = [time if time is not None else 0 for time in global_opt_times]

    bars1 = ax.bar(index - bar_width, dist_opt_times_clean, bar_width, label='Distributed Optimization with minimisation of execution times', color='b')
    bars3 = ax.bar(index + bar_width, global_opt_times_clean, bar_width, label='Global Optimization', color='r')

    # Set larger fonts for labels and title
    ax.set_xlabel('Image Dimension (pixels)', fontsize=25)
    ax.set_ylabel('Execution Time (seconds)', fontsize=25)
    ax.set_xticks(index)
    ax.set_xticklabels(dimensions, fontsize=20)
    ax.legend(fontsize=30)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='y', labelsize=20)
    #ax.set_title('Execution Time vs Image Dimension for Different Optimization Techniques (density = 0.05), LeNet-5', fontsize=24)
    
    plt.tight_layout()
    plt.savefig('LeNet5_execution_times_granularity_plot.png')
    plt.show()

def plot_line_chart(file_path):
    dimensions = []
    dist_opt_times = []
    global_opt_times = []

    with open(file_path, mode='r') as file:
        csv_reader = csv.reader(file)
        next(csv_reader)  # Skip header
        for row in csv_reader:
            dimension = int(row[0])
            dist_opt_time = row[1].strip()
            global_opt_time = row[3].strip()

            # Convert times to float if they are not empty
            dist_opt_time = float(dist_opt_time) if dist_opt_time else None
            global_opt_time = float(global_opt_time) if global_opt_time else None
            
            dimensions.append(dimension)
            dist_opt_times.append(dist_opt_time)
            global_opt_times.append(global_opt_time)
    
    # Prepare data for plotting
    fig, ax = plt.subplots(figsize=(18, 9))

    # Plot lines instead of bars
    ax.plot(dimensions, dist_opt_times, marker='o', linestyle='-', color='b', label='Distributed Optimization with minimisation of execution times', linewidth=2)
    ax.plot(dimensions, global_opt_times, marker='o', linestyle='-', color='r', label='Global Optimization', linewidth=2)

    # Set larger fonts for labels and title
    ax.set_xlabel('Image Dimension (pixels)', fontsize=25)
    ax.set_ylabel('Execution Time (seconds)', fontsize=25)
    ax.legend(fontsize=30)
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.tick_params(axis='x', labelsize=20)
    ax.tick_params(axis='y', labelsize=20)
    #ax.set_title('Execution Time vs Image Dimension for Different Optimization Techniques (density = 0.05), LeNet-5', fontsize=24)
    
    plt.tight_layout()
    plt.savefig('CifarNet_model_granularity_plot.png')
    plt.show()

if __name__ == "__main__":
    input_csv = 'CifarNet_model_granularity.csv'
    transformed_csv = 'transformed_CifarNet_model_granularity.csv'

    # input_csv = 'CifarNet_execution_times_imagedim.csv'
    # transformed_csv = 'transformed_CifaNet_execution_times_imagedim.csv'

    # Transform data and write to a new CSV file
    read_and_transform_csv(input_csv, transformed_csv)
    
    plot_line_chart(transformed_csv)  # For bar chart
    # plot_line_chart(transformed_csv) # For line chart
