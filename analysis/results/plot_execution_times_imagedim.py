import csv
import matplotlib.pyplot as plt
import numpy as np

def read_and_transform_csv(input_file, output_file):
    dimensions = []
    dist_opt_times = []
    global_opt_times = []
    dist_opt_statuses = []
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
                             "DistributedInterDeadlineTime", "DistributedInterDeadlineStatus",
                             "GlobalOptimizationTime", "GlobalOptimizationStatus"])
        for i in range(len(dimensions)):
            csv_writer.writerow([dimensions[i], dist_opt_times[i], dist_opt_statuses[i],
                                 global_opt_times[i], global_opt_statuses[i]])
# def plot_bar_chart(file_path):
#     dimensions = []
#     dist_opt_times = []
#     global_opt_times = []

#     with open(file_path, mode='r') as file:
#         csv_reader = csv.reader(file)
#         next(csv_reader)  # Skip header
#         for row in csv_reader:
#             dimension = int(row[0])
#             dist_opt_time = row[1].strip()
#             global_opt_time = row[3].strip()

#             # Convert times to float if they are not empty
#             dist_opt_time = float(dist_opt_time) if dist_opt_time else None
#             global_opt_time = float(global_opt_time) if global_opt_time else None
            
#             dimensions.append(dimension)
#             dist_opt_times.append(dist_opt_time)
#             global_opt_times.append(global_opt_time)
    
#     # Prepare data for plotting
#     bar_width = 0.15  # Reduced bar width
#     index = np.arange(len(dimensions))

#     fig, ax = plt.subplots(figsize=(18, 9))
    
#     # Filter out None values for plotting
#     dist_opt_times_clean = [time if time is not None else 0 for time in dist_opt_times]
#     global_opt_times_clean = [time if time is not None else 0 for time in global_opt_times]

#     bars1 = ax.bar(index - bar_width, dist_opt_times_clean, bar_width, label='Distributed Optimization with minimisation of execution times', color='b')
#     bars3 = ax.bar(index + bar_width, global_opt_times_clean, bar_width, label='Global Optimization', color='r')

#     # Set larger fonts for labels and title
#     ax.set_xlabel('Image Dimension (pixels)', fontsize=25)
#     ax.set_ylabel('Execution Time (seconds)', fontsize=25)
#     ax.set_xticks(index)
#     ax.set_xticklabels(dimensions, fontsize=20)
#     ax.legend(fontsize=30)
#     ax.grid(True, linestyle='--', alpha=0.7)
#     ax.tick_params(axis='y', labelsize=20)
#     #ax.set_title('Execution Time vs Image Dimension for Different Optimization Techniques (density = 0.05), LeNet-5', fontsize=24)
    
#     plt.tight_layout()
#     plt.savefig('LeNet5_execution_times_plot.png')
#     plt.show()
def plot_line_chart(file_paths, granularities):
    plt.figure(figsize=(14, 6.5))
    
    # Set consistent colors for Distributed and Global lines
    dist_color = 'b'  # Blue for Distributed Optimization
    global_color = 'r'  # Red for Global Optimization

    # Track if we've added the legend labels (to only add them once)
    dist_label_added = False
    global_label_added = False
    
    for file_path, granularity in zip(file_paths, granularities):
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

        # Plot Distributed Optimization with only one label
        if not dist_label_added:
            plt.plot(dimensions, dist_opt_times, linestyle='-', label='Distributed Optimization', color=dist_color)
            dist_label_added = True
        else:
            plt.plot(dimensions, dist_opt_times, linestyle='-', color=dist_color)
        
        # Plot Global Optimization with only one label
        if not global_label_added:
            plt.plot(dimensions, global_opt_times, linestyle='--', label='Global Optimization', color=global_color)
            global_label_added = True
        else:
            plt.plot(dimensions, global_opt_times, linestyle='--', color=global_color)

        # Add text label next to the last point for each line
        plt.text(dimensions[-1], dist_opt_times[-1], f'$\\gamma={granularity}$', fontsize=17, color=dist_color)
        plt.text(dimensions[-1], global_opt_times[-1], f'$\\gamma={granularity}$', fontsize=17, color=global_color)

    # Set plot labels and title
    plt.xlabel('Image Dimension (pixels)', fontsize=25)
    plt.ylabel('Opt. Execution Time (s)', fontsize=25)
    # plt.title('Execution Time vs Image Dimension for Different Granularities', fontsize=18)
    plt.legend(fontsize=22)
    plt.grid(True)
    plt.tick_params(axis='both', labelsize=20)

    plt.tight_layout()
    plt.savefig('execution_times_gran2_3_4_labeled_plot_new.png')
    plt.show()

if __name__ == "__main__":
    # CSV files for different granularities
    input_csvs = ['LeNet5_model_execution_times_imagedim_gran2.csv',
                  'LeNet5_model_execution_times_imagedim_gran3.csv',
                  'LeNet5_model_execution_times_imagedim_gran4.csv']

    granularities = [2, 3, 4]

    # Transform data and write to new CSV files (optional)
    for input_csv in input_csvs:
        transformed_csv = 'transformed_' + input_csv
        read_and_transform_csv(input_csv, transformed_csv)
    
    # Plot line chart for all granularities
    plot_line_chart([f'transformed_{csv}' for csv in input_csvs], granularities)
