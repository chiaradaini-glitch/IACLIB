import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.backends.backend_pdf as pdf
import numpy as np
import os
# import glob
import csv



if __name__ == "__main__":

    # ctx = ncu_report.load_report("../../build/profile.ncu-rep")
    # path = "benchmarks_results/run_test_2024-05-16_11:13:45"
    # path = "benchmarks_results/run_2024-05-16_11:13:45"
    path = "benchmarks_results/run_2024-05-22_11:43:18"

    # filtersAdditive = ['config', 'l2', 'L2']
    filtersAdditive = ['config']
    # filtersAdditive.append('hit')
    filtersAdditive.append('miss')
    filtersAdditive.append('size')
    # filtersAdditive.append('memory')


    # filtersSubtractive = ['device__attribute_confidential_computing_mode', 'device__attribute_display_name', 'launch__func_cache_config', '_launch__shared_mem_config_size']
    filtersSubtractive = ['device__attribute_confidential_computing_mode', 'device__attribute_display_name', 'launch__func_cache_config']
    # filtersSubtractive.append('.sum')
    filtersSubtractive.append('l1tex')



    per_metric_path = path + "/per_metric"
    out_csv_filepath = path + "/all_runs_filtered_merged_one_column_per_metric.csv"

    nbVals = 0
    filenames = [each for each in os.listdir(per_metric_path) if each.endswith('.csv')]



    headers=[]
    datas=[]
    for fName in filenames:
        # additive filtering
        doAddMetric = False
        for filt in filtersAdditive:
            if filt in fName:
                doAddMetric = True
                break
        # subtractive filtering
        if doAddMetric:
            doAddMetric = True
            for filt in filtersSubtractive:
                if filt in fName:
                    doAddMetric = False
                    break
        if doAddMetric:
            in_csv_filepath = per_metric_path + '/' + fName
            metric_name = fName[:-4]

            with open(in_csv_filepath, newline='') as in_csvfile:
                csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
                isFirstRow = True
                ys = []
                rowCount = 0
                doAddToFinalCsv = True # kindo err mgmt

                for row in csv_reader:
                    if isFirstRow:
                        # print("skip")
                        isFirstRow = False
                        nbVals = len(row)
                        for i in range(nbVals):
                            ys.append([])
                            
                    else:
                        try:
                            float(row[0])
                        except ValueError:
                            print("!!!!! Not a float @ " + str(rowCount) + ' in ' + in_csv_filepath + ". Skipping this file...")
                            doAddToFinalCsv = False
                            break

                        for i in range(nbVals):
                            ys[i] = np.append(ys[i], float(row[i]))
                    rowCount += 1


                # flatten data into vals
                vals = []
                if doAddToFinalCsv:
                    for y in ys:
                        for val in y:
                            vals.append(val)

                # similarity filtering: remove when values of a metric are similar
                if doAddToFinalCsv:
                    doAddToFinalCsv = False
                    firstTime = True
                    refVal = None
                    for val in vals:
                        if firstTime:
                            firstTime = False
                            refVal = val
                            # print("refVal: " + str(refVal))
                        else:
                            if val != refVal:
                                doAddToFinalCsv = True
                                break
                    if doAddToFinalCsv == False:
                        print("All vals are the same in " + metric_name + ". Skipping this file/metric...")

                                
                if doAddToFinalCsv:
                    headers.append(metric_name)
                    datas.append(vals)
    # end of reading all metrics



    # print("\n")
    # print(headers)
    # print("\n")
    # print(datas)


    datas = np.array(datas).T.tolist()
    print(f"\n*****************  Metrics ({len(headers)}) we keep: *****************************************************")
    # print(datas)
    for metric in headers:
        print(metric)
    print("\n*****************************************************************************************")

    with open(out_csv_filepath, 'w', newline='') as out_csvfile:
        csv_writer = csv.writer(out_csvfile, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)

        csv_writer.writerow(headers)
        for row in datas:
            csv_writer.writerow(row)
        print("Wrote " + out_csv_filepath)

    # pdfFile.close()
