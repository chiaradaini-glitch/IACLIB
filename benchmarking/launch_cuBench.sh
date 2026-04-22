#! /bin/bash

###############################################################################
# cd build
# ./cuBench


# all metrics
# flush all cache lines or not
# sudo /usr/local/cuda-12.2/bin/ncu -o profile -s 10 --csv ./cuBench 
# sudo /usr/local/cuda-12.2/bin/ncu --query-metrics

# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -o profile ./cuBench 
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -s 10 --csv -o profile ./cuBench 


# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -s 10 -o profile_${today} ./cuBench 
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --csv ./cuBench 
# filename=profile_$(today)
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --csv ./cuBench > $(filename)

# sudo /usr/local/cuda-12.2/bin/ncu -o profile -f --target-processes all ./cuBench


#####################################################################################################
# command-line-options-profile:
# cf. https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#command-line-options-profile
# metrics-structure:
# https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-structure
# metrics-reference:
# https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#metrics-reference
# memory-chart:
# https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-chart



# --cache-control all  : All GPU caches are flushed before each kernel replay iteration during profiling.
# --cache-control none : No GPU caches are flushed during profiling.

# ????? candidates metrics ????
# Warp Stall Reasons
# Warp Stall Reasons (Not Issued)
# Source Metrics
# L2 Cache Eviction Metrics +++
# Metric Groups
# Profiler Metrics ~


# sudo /usr/local/cuda-12.2/bin/ncu --csv --target-processes all --cache-control all ./cuBench > ncu-profile.txt
# sudo /usr/local/cuda-12.2/bin/ncu --csv --target-processes all --query-metrics group:memory__chart --cache-control all ./cuBench > ncu-profile.txt
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --query-metrics group:memory__chart --cache-control all -o profile ./cuBench
#
# sudo /usr/local/cuda-12.2/bin/ncu -f --target-processes all --metrics group:memory__chart --cache-control all -o profile ./cuBench
today=$(date +"%Y-%m-%d_%T")
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --metrics group:memory__chart --cache-control all -o profile_${today} ./cuBench
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --cache-control all -o profile_${today} ./cuBench
# sudo /usr/local/cuda-12.2/bin/ncu --set full --cache-control all -o profile_${today} ./cuBench
sudo /usr/local/cuda-12.2/bin/ncu --set full --cache-control all -o profile_${today} ../build/cuBench









# --metrics
# --query-metrics
# group:memory__chart
# group:memory__dram_table
# group:memory__l2_cache_evict_policy_table
# group:memory__l2_cache_table
# group:memory__shared_table

# today=$(date +"%Y-%m-%d_%T")
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -o profile_${today} ./cuBench 









# ncu-ui <MyReport.ncu-rep>
# ncu --query-metrics

# cd ..

# to get the profile file from your ssh client side 
# scp -o "ProxyJump riviere-a-2@bastion-in.univ-nantes.fr,riviere-a-2@srv-bastion-pers.iut-nantes.univ-nantes.prive" ari@172.21.176.253:/home/ari/dev/IACLIB/ncu-profile.txt ./