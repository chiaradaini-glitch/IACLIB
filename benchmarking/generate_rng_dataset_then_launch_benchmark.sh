#!/bin/bash

################################################
# Example how to use this script:
# > ./generate_rng_dataset_then_launch_benchmark.sh -g 1 -W 9 -H 7 -C 1 -f benchmarks_configs -d benchmarks_results/last_dataset_tmp -o benchmarks_results
# > ./generate_rng_dataset_then_launch_benchmark.sh -g 1 -W 9 -H 7 -C 1 -n 10 -f benchmarks_configs -d benchmarks_results/last_dataset_tmp -o benchmarks_results
# > ./generate_rng_dataset_then_launch_benchmark.sh -g 1 -W 256 -H 256 -C 1 -n 100 -f benchmarks_configs -d benchmarks_results/last_dataset_tmp -o benchmarks_results

################################################
# default "construtor" values
width="26"
height="26"
channels="3"
jsonModelDescFilesFolder="benchmarks_configs"
benchmarksRootFolder="benchmarks_results"
datasetFolder="benchmarks_results/last_dataset_tmp"
generateNewDataset="1"
nbRunPerConfig="1"

################################################
# check su
if [[ ! "$EUID" = 0 ]]; then
    # echo "Sufficent privilege: proceed"
# else
    # sudo -k # make sure to ask for password on next sudo ✱
    echo "Sufficent privilege is required to run ncu in this script."
    echo "You need to grant su privilege (eg. sudo) to proceed further."
    if sudo false; then
        echo "Wrong password. You do not have enough privilege "
        exit 1
    # else
        # echo "Alrighty. Let's do this."
    fi
fi

################################################
# parse args
while getopts "f:d:o:g:W:H:C:n:" opt; do
  case $opt in
    f)
    #   jsonModelDescFilepath=$OPTARG
      jsonModelDescFilesFolder=$OPTARG
      ;;
    d)
      datasetFolder=$OPTARG
      ;;
    o)
      benchmarksRootFolder=$OPTARG
      ;;
    g)
      generateNewDataset=$OPTARG # 0 or 1
      ;;
    W)
      width=$OPTARG  # image input width
      ;;
    H)
      height=$OPTARG # image input height
      ;;
    C)
      channels=$OPTARG # image input depth/channels
      ;;
    n)
      nbRunPerConfig=$OPTARG # runs repeated per config
      ;;
    \?)
      echo "Option invalide : -$OPTARG" >&2
      ;;
  esac
done

if [ $generateNewDataset = '0' ]; then
    echo "CAUTION! You chose to use a previously generated dataset."
    echo "Make sure to have the same model structure and the same input image dims for all your runs."
    read -p "Continue ? [y/n]" -n 1 -r
    echo    # (optional) move to a new line
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi


################################################
# loop over every json model desc files in input folder

# echo "shell|Repertoire du dataset genere : $datasetFolder"


today=$(date +"%Y-%m-%d_%T")

# Make a copy of all config files of this run to a <root-results-folder/run_DATE/configs folder.
runConfigsFolder="$benchmarksRootFolder/run_${today}/configs"
mkdir -p $runConfigsFolder
cp $jsonModelDescFilesFolder/*.json $runConfigsFolder/
# echo "WE HERE"
# echo "$jsonModelDescFilesFolder"
# echo "$runConfigsFolder"
# exit 2
# echo "$benchmarksRootFolder"
count=0
for jsonModelDescFilepath in $jsonModelDescFilesFolder/*.json; do 
    if [ -f "$jsonModelDescFilepath" ]; then 
        echo -ne "Processing $jsonModelDescFilepath..."\\r 
        benchmarkFolder="$benchmarksRootFolder/run_${today}/config_$count"
        # echo "-------------------------------------"
        # echo "$benchmarksRootFolder"
        # echo "${today}"
        # echo "$count"
        # echo "$benchmarksRootFolder/run_"
        # echo "$benchmarksRootFolder/run_$today"
        # echo "$benchmarksRootFolder/run_$today/config_$count"
        # echo "$benchmarkFolder"
        # echo "-------------------------------------"

        mkdir -p $datasetFolder
        mkdir -p $benchmarkFolder

        if [ $generateNewDataset = '1' ]; then
        echo -ne "Processing $jsonModelDescFilepath - Generating new random dataset..."\\r
            python ../lib/tools/generate_ref_and_test_dataset.py -W $width -H $height -C $channels -f $jsonModelDescFilepath -d $datasetFolder > $benchmarkFolder/gen_dataset.log
            sleep 0.1s
        fi

        # Make a copy of all input files to result/output folder. This allow to reproduce each run.
        echo -ne "Processing $jsonModelDescFilepath - Copying config files...         "\\r
        cp $jsonModelDescFilepath $benchmarkFolder
        cp $datasetFolder/*.csv $benchmarkFolder

        # sudo /usr/local/cuda-12.2/bin/ncu --set full --cache-control all -o profile_${today} ../build/cuBench -f $fileName -d $datasetFolder
        # sudo /usr/local/cuda-12.2/bin/ncu --set full --cache-control all -o $benchmarkOutputFolder/profile_${today} ../build/cuBench -f $fileName -d $datasetFolder > $benchmarkOutputFolder/profile_${today}.log

        # echo -n "benchmark running..."
        echo -ne "Processing $jsonModelDescFilepath - Benchmark running...            "\\r
        # for i in $(seq 1 $nbRunPerConfig);
        for (( i = 0; i < $nbRunPerConfig; i++ ))
        do
          echo -ne "Processing $jsonModelDescFilepath - Benchmark running...  $((i+1))/$nbRunPerConfig       "\\r
          sudo /usr/local/cuda-12.2/bin/ncu -f --set full --cache-control all -o $benchmarkFolder/profile_$i ../build/cuBench -f $(pwd)/$jsonModelDescFilepath -d $datasetFolder > $benchmarkFolder/profile_$i.log
        done
        # sudo /usr/local/cuda-12.2/bin/ncu -f --set full --cache-control all -o $benchmarkFolder/profile ../build/cuBench -f $(pwd)/$jsonModelDescFilepath -d $datasetFolder > $benchmarkFolder/profile.log
        echo     "Processing $jsonModelDescFilepath done.                             "
        ((count=count+1))

    fi 
done

# exit 2

# lib/model/TEST/test_cnn_model_desc.json