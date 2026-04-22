# export PYTHONPATH=/opt/nvidia/nsight-compute/2023.3.1/extras/python
print("############################################################################################")
print("Execute this once per session before this script to be able to use NVIDIA module: ncu_report")
print("> export PYTHONPATH=/opt/nvidia/nsight-compute/2023.3.1/extras/python")
print("############################################################################################")

# cf. https://docs.nvidia.com/nsight-compute/CustomizationGuide/index.html#python-report-interface
import ncu_report
import os
import glob
import csv
import numpy as np
# import itertools
import json


def unique_everseen(iterable, key=None):
    # "List unique elements, preserving order. Remember all elements ever seen."
    # unique_everseen('AAAABBBCCDAABBB') → A B C D
    # unique_everseen('ABBcCAD', str.casefold) → A B c D
    seen = set()
    if key is None:
        for element in filterfalse(seen.__contains__, iterable):
            seen.add(element)
            yield element
    else:
        for element in iterable:
            k = key(element)
            if k not in seen:
                seen.add(k)
                yield element

# print('####################################')

def print_kernels_list(kernels):
    print("#### CUDA kernels in report %s ###########################################################", ncu_rep_file)
    for index, kernel in enumerate(kernels):
        print(f"{index}: {kernel}")

        # print(f"{kernel}'s demangled name: {kernel.name(ncu_report.IAction.NameBase_MANGLED)}")
        # print(f"{kernel}'s signature: {kernel.name(ncu_report.IAction.NameBase_DEMANGLED)}")



def print_all_infos(ncu_rep_file, kernels):
    print(f"#### Metrics in report {ncu_rep_file} ###########################################################")

    for index, kernel in enumerate(kernels):
        print(f"{index}: {kernel}")

        # print(f"{kernel}'s demangled name: {kernel.name(ncu_report.IAction.NameBase_MANGLED)}")
        # print(f"{kernel}'s signature: {kernel.name(ncu_report.IAction.NameBase_DEMANGLED)}")

        print(f"#### Metrics of CUDA kernel {kernel} ###########################################################")
        for name in kernel:
            if "breakdown" in name:
                # print(name)
            # breakdown_name = "breakdown:sm__throughput.avg.pct_of_peak_sustained_elapsed"
                breakdown_metric = kernel[name]
                metric_names = breakdown_metric.value().split(",")

                print(f"metric {name}:")
                for name in metric_names:
                    print(f"  {name}: {kernel[name].value():.2f}%")


def print_all_metric_groups(ncu_rep_file,kernels):
    # print(f"#### Metrics groups in report {ncu_rep_file} #######################################")
    kernel = kernels[0]
    kernel_name = str(kernel) 
    # print(kernel_name)
    for name in kernel:

        if True:
            # print(name)
            print("metric group , metric name , metric value")
            metric = kernel[name]
            metricVal = metric.value()

            if (type(metricVal) is float) or (type(metricVal) is int):
                # print(str(metric) + " , " + str(metricVal))
                print(" , " + str(metric) + " , " + str(metricVal))

            elif(type(metricVal) is list):
                submetrics = metricVal
                if (len(submetrics)>1):
                    for submetric in submetrics:
                        submetricVal = kernel[submetric].value()
                        # print(submetric + " , " + str(submetricVal))
                        print(str(metric) + " , " + submetric + " , " + str(submetricVal))
                else:     
                    # print(str(metric) + " , " + str(metricVal.value()))
                    print(" , " + str(metric) + " , " + str(metricVal.value()))

            elif(type(metricVal) is str):
                submetrics = metricVal.split(",")
                if (len(submetrics)>1):
                    for submetric in submetrics:
                        submetricVal = kernel[submetric].value()
                        # print(submetric + " , " + str(submetricVal))
                        print(str(metric) + " , " + submetric + " , " + str(submetricVal))
                else:     
                    # print(str(metric) + " , " + metricVal)
                    print(" , " + str(metric) + " , " + metricVal)

            else:
                print("!!! Not implemented/processed yet !!!")




def test(kernels):
    for index, kernel in enumerate(kernels):
        # print(f"{index}: {kernel}")

        # print(f"{kernel}'s demangled name: {kernel.name(ncu_report.IAction.NameBase_MANGLED)}")
        # print(f"{kernel}'s signature: {kernel.name(ncu_report.IAction.NameBase_DEMANGLED)}")

        print(f"#### Metrics of CUDA kernel {index}:{kernel} ###########################################################")
        for name in kernel:
            print(f"metric {name}:")
            breakdown_metric = kernel[name]
            metric_names = breakdown_metric.value().split(",")
            for name in metric_names:
                print(f"  {name}: {kernel[name].value():.2f}%")

        print("break loop");break



def raw_csv_report_to_filter_csv(kernel_name, metrics_filter):
    with open('raw_report_' + kernel_name + '.csv', newline='') as in_csvfile:
        csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
        with open('filtered_report_' + kernel_name + '.csv', 'w', newline='') as out_csvfile:
            csv_writer = csv.writer(out_csvfile, delimiter=',',
                                    quotechar='|', quoting=csv.QUOTE_MINIMAL)
            csv_writer.writerow(['metric group', 'metric name', 'metric value'])
            for row in csv_reader:
                for filt in metrics_filter:
                    if filt in row[1]:
                        # print(', '.join(row))
                        csv_writer.writerow(row)

def isMetricAlreadyKnown(metric, metricLabels, metricVal, metricVals):
    alreadyKnown = False
    idx = 0
    for m in metricLabels:
        if str(metric) == m[1]: # check only in matric name part [1] not in group name part [0]
        # if (str(metric) == m[1]) and (metricVal == metricVals[idx]): # check only in matric name part [1] not in group name part [0]
            # print(str(metricVal) + "  =?  " + metricVals[idx])
            # print(metricVals[idx])
            # exit()
            if str(metricVal) == str(metricVals[idx]): # check only in matric name part [1] not in group name part [0]
                # print("DUPLICATES!!!???? " + str(metric)  + " ALREADY KNOWN IN " + str(m[0]) + ". SKIPPING...")
                alreadyKnown = True
                break
        idx+=1
    return alreadyKnown


def extract_entire_ncu_report_to_csv(kernels, output_folder, runID=0):

    # metricGroups    = [] 
    # metricNames     = []
    metricLabels    = [] 
    metricVals      = []
    for kernel in kernels:

        kernel_name = str(kernel) 
        with open(output_folder + '/raw_report_' + kernel_name + '_' + str(runID) + '.csv', 'w', newline='') as csvfile:
            csv_writer = csv.writer(csvfile, delimiter=',',
                                    quotechar='|', quoting=csv.QUOTE_MINIMAL)
            csv_writer.writerow(['metric group', 'metric name', 'metric value'])
            # print("metric group , metric name , metric value")
            # kernel = kernels[0]
            # debugCounter = 0
            for name in kernel:
                # debugCounter += 1
                # if debugCounter>1:
                #     break
                # print(name)
                metric = kernel[name]
                metricVal = metric.value()

                if (type(metricVal) is float) or (type(metricVal) is int):
                    # if 'smsp__pcsamp_warps_issue_stalled_imc_miss_not_issued' in str(metric):
                    #     print('no group')
                    #     print(metric)
                    # check if already known. TODO TOCHECK !!! Are metrics names unique even if in different group?
                    if not isMetricAlreadyKnown(metric, metricLabels, metricVal, metricVals):
                        # print(" , " + str(metric) + " , " + str(metricVal))
                        csv_writer.writerow(['', metric, metricVal])
                        # metricGroups.append('')
                        # metricNames.append(str(metric))
                        metricLabels.append(['', str(metric)])
                        metricVals.append(metricVal)

                        


                elif(type(metricVal) is list):
                    submetrics = metricVal
                    if (len(submetrics)>1):
                        for submetric in submetrics:
                            submetricVal = kernel[submetric].value()
                            # print(submetric + " , " + str(submetricVal))
                            # print(str(metric) + " , " + submetric + " , " + str(submetricVal))
                            csv_writer.writerow([metric, submetric, metricVal])
                            # metricGroups.append(str(metric))
                            # metricNames.append(str(submetric))
                            metricLabels.append([str(metric), str(submetric)])
                            metricVals.append(str(metricVal))
                            # if 'smsp__pcsamp_warps_issue_stalled_imc_miss_not_issued' in str(submetric):
                            #     print('here')
                    else:     
                        # print(str(metric) + " , " + str(metricVal.value()))
                        # print(" , " + str(metric) + " , " + str(metricVal.value()))
                        csv_writer.writerow(['', metric, metricVal.value()])
                        # metricGroups.append('')
                        # metricNames.append(str(metric))
                        metricLabels.append(['', str(metric)])
                        metricVals.append(str(metricVal.value()))
                        # if 'smsp__pcsamp_warps_issue_stalled_imc_miss_not_issued' in str(metric):
                        #     print('here')

                elif(type(metricVal) is str):
                    submetrics = metricVal.split(",")
                    if (len(submetrics)>1):
                        for submetric in submetrics:
                            submetricVal = kernel[submetric].value()
                            # print(submetric + " , " + str(submetricVal))
                            # print(str(metric) + " , " + submetric + " , " + str(submetricVal))
                            csv_writer.writerow([metric, submetric, submetricVal])
                            # metricGroups.append(str(metric))
                            # metricNames.append(str(submetric))
                            metricLabels.append([str(metric), str(submetric)])
                            metricVals.append(str(submetricVal))
                            # if 'smsp__pcsamp_warps_issue_stalled_imc_miss_not_issued' in str(submetric):
                            #     print('in group')
                            #     print(metric)
                    else:     
                        # print(str(metric) + " , " + metricVal)
                        # print(" , " + str(metric) + " , " + metricVal)
                        csv_writer.writerow(['', metric, metricVal])
                        # metricGroups.append('')
                        # metricNames.append(str(metric))
                        metricLabels.append(['', str(metric)])
                        metricVals.append(str(metricVal))
                        # if 'smsp__pcsamp_warps_issue_stalled_imc_miss_not_issued' in str(metric):
                        #     print('here')
                else:
                    print("!!! Not implemented/processed yet !!!")
    # return metricLabels, metricVals
    return metricLabels, metricVals




def generate_csv_file_of_raw_merged_reports(benchmarksRootFolder, benchmarkRunSession, runID=0, add_conf_in_csv=False):
    runSessionFolder = benchmarksRootFolder + "/" +"run_" + benchmarkRunSession 

    folders = next(os.walk(runSessionFolder), (None, [], None))[1]  # [] if no file
    # print(folders)
    # here we just need the number of "config_x"-like folders 
    configFolders = list(filter(lambda elem: "config_" in elem, folders))
    # print(configFolders)
    # configFolders = sorted(configFolders)
    # print(configFolders)

    allMetricVals=[]
    allMetricLabels=[]
    firstTime = True
    header=['metric group', 'metric name']
    for configIdx in range(len(configFolders)):
        # configName = os.path.basename(os.path.dirname(firstJsonFilename))
        configName = 'config_' + str(configIdx)
        firstJsonFilename = glob.glob(runSessionFolder + '/' + configName + '/*.json')[0]
        # print(configName, configIdx)
        config_label = os.path.basename(firstJsonFilename)
        # if (configName !='config_' + str(configIdx)): # just to be sure
        #     print("WTF?!", configName, configIdx)


        header.append( configName + ":" + config_label[:-5])
        # print(firstJsonFilename[:-5])
        # print(header)
        benchmarkConfigFolder = runSessionFolder + "/config_" + str(configIdx)
        # print(benchmarkConfigFolder)
        ncu_rep_file = benchmarkConfigFolder + "/profile_" + str(runID) + ".ncu-rep"
        report = ncu_report.load_report(ncu_rep_file)
        kernels = report[0]

        metricLabels, metricVals = extract_entire_ncu_report_to_csv(kernels, benchmarkConfigFolder, runID)
        # for mls in metricLabels:
        #     for ml in mls:
        #         if 'smsp__pcsamp_warps_issue_stalled_imc_miss' in ml:
        #             print(mls)
        # exit()
        # print(len(metricLabels))
        # print(len(metricVals))
        if add_conf_in_csv:
            with open(firstJsonFilename, "r") as json_config_file:
                conf = json.load(json_config_file)
                # print(template_conf['network']['layers'][0]['force_cuda_threads_conf']['numThreadsPerBlock_x'])
                granularity             = conf['network']['layers'][0]['granularity']
                metricLabels.append(["config", "granularity"])
                metricVals.append(str(granularity))
                numThreadsPerBlock_x    = conf['network']['layers'][0]['force_cuda_threads_conf']['numThreadsPerBlock_x']
                metricLabels.append(["config", "numThreadsPerBlock_x"])
                metricVals.append(str(numThreadsPerBlock_x))
                numBlocks_x             = conf['network']['layers'][0]['force_cuda_threads_conf']['numBlocks_x']
                metricLabels.append(["config", "numBlocks_x"])
                metricVals.append(str(numBlocks_x))

        allMetricVals.append(metricVals)

        if firstTime:
           allMetricLabels = metricLabels
           firstTime = False
        # else:
            # check things are the same?
    a = np.array(allMetricLabels)
    b = np.array(allMetricVals).T
    c = np.append(a, b, axis=1)
    rows = c.tolist()
    raw_merged_reports_filepath = runSessionFolder + '/raw_merged_reports_' + str(runID) + '.csv'
    with open(raw_merged_reports_filepath, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
        csv_writer.writerow(header)
        for row in rows:
            # print(row)
            csv_writer.writerow(row)
            # exit()
    print("csv_file_of_raw_merged_reports generated:\n\t", raw_merged_reports_filepath)
    return raw_merged_reports_filepath, metricLabels


def generate_csv_file_of_filtered_merged_reports_with_no_constant_metrics(csv_filename, output_path):
    no_constant_metrics_filepath = output_path + '/raw_filtered_reports_with_no_constant_metrics.csv'
    constant_metrics_filepath = output_path + '/raw_filtered_reports_constant_metrics.csv'


    with open(csv_filename, 'r', newline='') as in_csvfile:
        csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
        with open(no_constant_metrics_filepath, 'w', newline='') as out_csvfile:
            csv_writer_filtered = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
            with open(constant_metrics_filepath, 'w', newline='') as out_csvfile:
                csv_writer_const = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)

                isFirstRow = True
                for row in csv_reader:
                    if isFirstRow:
                        csv_writer_filtered.writerow(row)
                        csv_writer_const.writerow(row[:2])
                        isFirstRow = False
                    else:
                        doSaveRow = False
                        refVal = row[2]
                        for val in row[3:]:
                            if (val != refVal):
                                doSaveRow = True
                                break
                        if doSaveRow:
                            csv_writer_filtered.writerow(row)
                        else:
                            csv_writer_const.writerow(row[:3])
    print("csv_file_of_filtered_merged_reports_with_no_constant_metrics generated:\n\t", no_constant_metrics_filepath)
    print("csv_file_of_filtered_merged_reports_with_constant_metrics generated:\n\t", constant_metrics_filepath)
    return no_constant_metrics_filepath, constant_metrics_filepath


def generate_per_metric_csv_files_from_raw_csv_files(csv_filenames, metricLabels=None):
    # print("TODO")
    # print(csv_filenames)
    # metricLabels = metricLabels[:5]
    # print(metricLabels)

    out_dir = os.path.dirname(csv_filenames[0])
    out_dir = out_dir + '/per_metric'
    if not os.path.exists(out_dir): # make dir if it does not exist
        os.makedirs(out_dir)    

    count  = 0
    for mGroup, mName in metricLabels:
        out_csv_filepath = out_dir + '/' + str(mGroup) + '_' + str(mName) + '.csv'
        with open(out_csv_filepath, 'w', newline='') as out_csvfile:
            csv_writer = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)

            firstTime = True
            for fName in csv_filenames:
                with open(fName, newline='') as in_csvfile:
                    csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
                    for row in csv_reader:
                        # print("row:")
                        # print(row)
                        if (firstTime): # cpy header once
                            csv_writer.writerow(row[2:])
                            firstTime = False

                        # print("row[0]")
                        # print(row[0])
                        # print(mGroup)
                        # print(row[1])
                        # print(mName)
                        if (row[0] == mGroup) and (row[1]==mName):
                            csv_writer.writerow(row[2:])
                            break
        count += 1
    print(str(count) + " per metric csv files were created in " + out_dir)
    return out_dir

    

# with metrics_filter of this form:
# metrics_filter = ['string_in_metric_name1', 'string_in_metric_name2', ...]
def raw_csv_report_to_filtered_csv(in_csv_filepath, metrics_filter):
    
    suffix = metrics_filter[0]
    if len(metrics_filter)>1:
        for filt in metrics_filter[1:]:
            suffix = suffix + '_' + filt
    
    out_csv_filepath = os.path.dirname(in_csv_filepath) + '/filtered_report_by_' + suffix + '.csv'

    if False:
        with open(in_csv_filepath, newline='') as in_csvfile:
            csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
            with open(out_csv_filepath, 'w', newline='') as out_csvfile:
                csv_writer = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
                isFirstRow = True
                for row in csv_reader:
                    if isFirstRow:
                        csv_writer.writerow(row)
                        isFirstRow = False
                    for filt in metrics_filter:
                        longMetricName = row[0]+row[1] 
                        if filt in longMetricName:
                            csv_writer.writerow(row)
    else:
        dirty_filtered = []
        with open(in_csv_filepath, newline='') as in_csvfile:
            csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
            isFirstRow = True
            for row in csv_reader:
                if isFirstRow:
                    dirty_filtered.append(row)
                    isFirstRow = False
                for filt in metrics_filter:
                    longMetricName = row[0]+row[1] 
                    if filt in longMetricName:
                        dirty_filtered.append(row)

        clean_filtered = list(unique_everseen(dirty_filtered, key=frozenset))

        with open(out_csv_filepath, 'w', newline='') as out_csvfile:
            csv_writer = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
            for row in clean_filtered:
                csv_writer.writerow(row)
    print("raw_csv_report_to_filtered_csv file generated:\n\t", out_csv_filepath)
    return out_csv_filepath

if __name__ == "__main__":

    # ctx = ncu_report.load_report("../../build/profile.ncu-rep")
    benchmarksRootFolder = "benchmarks_results"
    # benchmarkRunSession = "2024-05-07_11:54:30"

    # benchmarkRunSession = "2024-05-16_11:13:45"
    benchmarkRunSession = "2024-05-22_11:43:18"
    # benchmarkRunSession = "test_2024-05-16_11:13:45"


    # folders = next(os.walk(benchmarkRunSession + '/'), (None, [], None))[1]  # [] if no file
    # print(folders)
    # here we just need the number of "config_x"-like folders 
    # profileFiles = list(filter(lambda elem: ".ncu-rep" in elem, folders))
    firstProfilesFolder = benchmarksRootFolder + '/run_' + benchmarkRunSession + '/config_0/*.ncu-rep'
    profileFilenamesList = glob.glob(firstProfilesFolder)
    # print(firstProfilesFolder)
    # print(profileFilenamesList)
    # print(len(profileFilenamesList))
    # exit()

    csv_filenames = []
    metricLabels = None
    firstTime = True
    for runID in range(0,len(profileFilenamesList)):
        csv_filename, ml = generate_csv_file_of_raw_merged_reports(benchmarksRootFolder, benchmarkRunSession, runID, True)
        if (firstTime):
            metricLabels = ml
            firstTime = False
        csv_filenames.append(csv_filename)

    per_metric_out_dir = generate_per_metric_csv_files_from_raw_csv_files(csv_filenames, metricLabels)

    # raw_csv_report_to_filtered_csv(no_constant_metrics_filepath, filter)


    # # csv_filename = benchmarksRootFolder + "/" +"run_" + benchmarkRunSession + '/raw_merged_reports.csv'
    # no_constant_metrics_filepath, constant_metrics_filepath = generate_csv_file_of_filtered_merged_reports_with_no_constant_metrics(csv_filename, benchmarksRootFolder + "/" +"run_" + benchmarkRunSession)

    # filter = ['hit', 'miss', 'cache']
    # raw_csv_report_to_filtered_csv(no_constant_metrics_filepath, filter)

    # filter = ['time']
    # raw_csv_report_to_filtered_csv(no_constant_metrics_filepath, filter)


