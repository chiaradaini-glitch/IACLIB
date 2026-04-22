import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.backends.backend_pdf as pdf
import numpy as np
import os
# import glob
import csv



def createPlotAndSaveToPDF(xs, ys, xLabel, yLabel, title, pdfFile):
    # plt.figure(figsize=(8, 6))
    plt.figure()
    plt.plot(xs, ys, '.')
    plt.title(title)
    plt.xlabel(xLabel)
    plt.ylabel(yLabel)
    # plt.ticklabel_format(axis='both', style='sci', scilimits=(0, 0), useOffset=False, useMathText=True)
    # plt.gca().yaxis.get_major_formatter().set_useOffset(False)
    # plt.gca().xaxis.get_major_formatter().set_useOffset(False)    
    # plt.gca().xaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    plt.gca().yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    pdfFile.savefig(plt.gcf())
    plt.close()









if __name__ == "__main__":



    # ctx = ncu_report.load_report("../../build/profile.ncu-rep")
    path = "benchmarks_results/run_2024-05-13_16:59:11" + "/"
    filename = "raw_filtered_reports_with_no_constant_metrics.csv"
    in_csv_filepath =  path + filename 

    pdfFile = pdf.PdfPages('raw_plots_report.pdf')

    nbVals = 0
    xs = []
    ys = []
    xLabel = "granularity"
    with open(in_csv_filepath, newline='') as in_csvfile:
        csv_reader = csv.reader(in_csvfile, delimiter=',', quotechar='|')
        isFirstRow = True
        for row in csv_reader:
            if isFirstRow:
                print("skip")
                isFirstRow = False
                nbVals = len(row)-2
                xs = range(1,nbVals+1)
            else:
                # yLabel = row[1]
                # title = "1 thread"
                yLabel = ""
                title = row[1]
                ys = row[2:]
                # print(xs)
                # print(ys)
                createPlotAndSaveToPDF(xs, ys, xLabel, yLabel, title, pdfFile)
                # break



    pdfFile.close()
