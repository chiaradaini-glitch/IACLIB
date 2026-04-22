# IACLIB Benchmarking Tools

**Description:**

IACLIB Benchmarking Tools are avalaible to setup, launch and post process benchmarks' batches oll to get CSV results file of HW metrics of the target chip.
(ONLY AVALAIBLE FOR Nvidia GPU ATM.)

## Table of Contents


## Main objective

The main IACLIB goal is, at the end of the day, to provide a time-deterministic RT IA inference lib.

To do so, **first** we need to study the behaviour of a target chip running any specific inference test code.

**Second**, after analysis, we should be able to design more RT-compliant candidate code.

**Third**, we need to test/check that a candidate code fulfill the RT requirement.

This benchmarking toolset address the **first** and **third** points by providing a tool to get inference execution mesurement data.

## Prerequisite

This toolset has been tested with CUDA 12.3 on a jetson Orin with  
 - **Nvidia Nsight Compute CLI** (AKA ncu). See installation instructions at nvidia.com
 - **python >=3.8**
 - **numpy**  
 - **pytorch** for some python scripts. See Pytorch installation instructions for your setup at pytorch.com.

## Benchmark tools structure explained

### Few definitions:

- A **run** is the execution of an inference. Meaning one execution of the program *cuBench* which launch one  inference following a specif model **config** and an input dataset.
- A **config** is a CNN model structure (AKA state_dict) described in a json file. This file may also contain special benchmark's settings such as granularity, number of blocks, number of threads per block, etc.
- A **session** is a whole benchmarks session executing automatically a batch of many **runs** per **config** and this for many **configs**

<details>
  <summary>Click to show an example of a **session** structure</summary>

| session | configs | runs |
| ------- | ------- | ---- |
| session of 15/07/2024 | CNN type A | inference 1 |
| | | ... |
| | | inference 100 |
| | CNN type B | inference 1 |
| | | ... |
| | | inference 100 |
| | ... | ... |
| | CNN type X | inference 1 |
| | | ... |
| | | inference 100 |

</details>

The basic idea behind the **session** is to launch just once a large batch of inferences for a lots of differents model/inference **configs** automaticaly.

Warning: A large session can take several days to finish and generate several GB of data.

### Default folders:

`./benchmarking/benchmarks_configs` : This is where IACLIB model data and inference **config** files are set before launching a session.

`./benchmarking/benchmarks_results` : This is where output benchmarks results are saved during the session.



## Setup a benchmark session


To start automaticaly a whole session it is required to setup all the **configs** (JSON files) you want first.

### Manualy
In the folder :
`./benchmarking/benchmarks_configs`

If there is no **configs** files, you can copy the template JSON file : [template_conv_gxx_txx_bxx.json](benchmarking/template_conv_gxx_txx_bxx.json) in `./benchmarking/benchmarks_configs` 

Rename and/or edit files in this folder according to your needs.
Details about variables of a config can be seen in the template file. Variables' names should be self-explanatory.

You can have as many config files as you want in this folder. Each **configs** file there will trigger at least one inference run during the benchmark session.


### Automatically
You can also generate automatically multiple **configs** files at once.

Edit [generate_benchmarks_configs.py](benchmarking/generate_benchmarks_configs.py) and change granularity, cuda threads and cuda blocks ranges values according to your needs. Save.

Execute the script:

> cd ./benchmarking

> python3 generate_benchmarks_configs.py

Checks newly created config files in `./benchmarking/benchmarks_configs`


## Launch a benchmark session
Warning. This process may take a while depending of your **configs**' sets.

To launch a whole benchmark session uses the script: `generate_rng_dataset_then_launch_benchmark.sh`.
<details>
  <summary>Click for args details</summary>

- -g "0/1" : regenerate a new random dataset for each configs. **Warning! This slowdown the whole session.** 
  
- -W "number" : width

- -H "number" : height

- -C "number" : channels

- -f "path" : path of input configs's folder

- -d "path" : path of input data folder

- -o "path" : path of folder to save output results 

- -n "number" : number of runs repeated for each config. (to reduce statistical oddities/outliers)

</details>

Examples :
> ./generate_rng_dataset_then_launch_benchmark.sh -g 1 -W 9 -H 7 -C 1 -f benchmarks_configs -d benchmarks_results/last_dataset_tmp -o benchmarks_results

> ./generate_rng_dataset_then_launch_benchmark.sh -g 0 -W 9 -H 7 -C 1 -n 10 -f benchmarks_configs -d benchmarks_results/last_dataset_tmp -o benchmarks_results

**Note :**
If you don't need a whole new random dataset for each config (eg. all the run use the same width, height, channels and layers settings), it will be faster to generate a random dataset once first with the script: `generate_ref_and_test_dataset.py`.
After that, you can use `generate_rng_dataset_then_launch_benchmark.sh` with `-g 0`

<details>
  <summary>Click for args details</summary>

- -W "number" : width

- -H "number" : height

- -C "number" : channels

- -f "path" : path of JSON config file

- -d "path" : path of folder to save generated dataset

</details>

Example:

> python ./lib/tools/generate_ref_and_test_dataset.py -W 28 -H 28 -C 3 -f "inferenceConfig_01.json" -d "datasetFolder"

## Extract results

All results files are located by default in `./benchmarking/benchmarks_results`

- It is recommended to process results on an other PC with more disk space. You can adapt and use the script `import_nsight_report_from_orin.sh` from the other PC.

- To extract and convert all raw metrics data from all runs of a whole session into CSV files, you can use the script `extract_nsight_data_V2.py`.
Edit the main function of this script according to your needs then execute it.
> python extract_nsight_data_V2.py


- You may also want to filter some metrics and gather all raw CSV files into one with one metric per column.
Edit the main function of the script `merge_all_one_column_per_metric.py` according to your needs then execute it.
> python extract_nsight_data_V2.py

## WIP results analysis tools

- To generate plots in pdf format you may use or adapt the script : `generate_pdf_of_plots_from_csv_file_v2.py`

- To analyse correlations between metrics in order to drop irrelevant metrics you may use or adapt the script: `analyse02.py` or `analyse01.py` 