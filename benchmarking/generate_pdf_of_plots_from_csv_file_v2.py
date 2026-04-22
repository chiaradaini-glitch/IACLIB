import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.backends.backend_pdf as pdf
import numpy as np
import os
# import glob
import csv



def createPlotAndSaveToPDF(xs, ys, xLabel, yLabel, title, pdfFile):
    # print(title)
    # print(xs)
    # print(ys)

    # return
    plt.figure(figsize=(8, 6))
    # plt.figure()
    # plt.plot(xs, ys, '.')
    plt.boxplot(ys)
    plt.title(title)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)

    # plt.ticklabel_format(axis='both', style='sci', scilimits=(0, 0), useOffset=False, useMathText=True)
    # plt.gca().yaxis.get_major_formatter().set_useOffset(False)
    # plt.gca().xaxis.get_major_formatter().set_useOffset(False)    
    # plt.gca().xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))

    plt.gca().yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
    pdfFile.savefig(plt.gcf())
    plt.close()

    # fig = plt.figure(figsize =(10, 7))
    
    # # Creating axes instance
    # ax = fig.add_axes([0, 0, 1, 1])
    
    # # Creating plot
    # bp = ax.boxplot(ys)
    
    # # show plot
    # pdfFile.savefig(plt.gcf())
    # # plt.show()
    # plt.close()









if __name__ == "__main__":

    # ctx = ncu_report.load_report("../../build/profile.ncu-rep")
    # path = "benchmarks_results/run_test_2024-05-16_11:13:45"
    path = "benchmarks_results/run_2024-05-16_11:13:45"
    filters = ['l2', 'L2']
    pdfFile = pdf.PdfPages(path + '/synthetic_plots_report.pdf')

    per_metric_path = path + "/per_metric"

    nbVals = 0
    # xs = []
    # ys = []
    xLabel = "granularity"

    # filenames = next(walk(path), (None, None, []))[2]  # [] if no file
    filenames = [each for each in os.listdir(per_metric_path) if each.endswith('.csv')]
    # filenames = [filenames[2]] # for test/debug

    # filter some files/metrics (additive)
    for fName in filenames:
        doGenerate = False
        for filt in filters:
            if filt in fName:
                doGenerate = True
                break

        if doGenerate:
            in_csv_filepath = per_metric_path + '/' + fName
        
            with open(in_csv_filepath, newline='') as in_csvfile:
                csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
                isFirstRow = True
                xs = []
                ys = []
                dataIdx = 0
                rowCount = 0
                doWriteToPdf = True # kindo err mgmt
                for row in csv_reader:
                    if isFirstRow:
                        # print("skip")
                        isFirstRow = False
                        nbVals = len(row)
                        xs = range(1,nbVals+1) # force granularity vals here: TODO better!
                        for i in range(nbVals):
                            # ys.append([])
                            # ys.append(np.array([0]))
                            ys.append([])
                            
                    else:
                        # yLabel = row[1]
                        # title = "1 thread"
                        yLabel = ""
                        title = fName[:-4]
                        try:
                            float(row[0])
                        except ValueError:
                            print("Not a float @ " + str(rowCount) + ' in ' + in_csv_filepath + ". Skipping this file...")
                            doWriteToPdf = False
                            break

                        for i in range(nbVals):
                            ys[i] = np.append(ys[i], float(row[i]))
                    rowCount += 1


                        # print(xs)
                        # print(ys)
                        # createPlotAndSaveToPDF(xs, ys, xLabel, yLabel, title, pdfFile)
                        # break
                # refVal = ys[0][0]
                if doWriteToPdf:
                    doWriteToPdf = False
                    firstTime = True
                    refVal = None
                    for y in ys:
                        if doWriteToPdf:
                            break
                        for val in y:
                            if firstTime:
                                firstTime = False
                                refVal = val
                                # print("refVal: " + str(refVal))
                            else:
                                if val != refVal:
                                    doWriteToPdf = True
                                    break
                    if doWriteToPdf == False:
                        print("All vals are the same in " + title + ".Skipping this file...")

                                


                if doWriteToPdf:
                    # print("ys: " + str(ys))
                    # print("title: " + str(title))
                    createPlotAndSaveToPDF(xs, ys, xLabel, yLabel, title, pdfFile)



    pdfFile.close()
