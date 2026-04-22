#! /bin/bash

###############################################################################
cd build
# ./cuBench

# all metrics
today=$(date +"%Y-%m-%d_%T")
sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -o profile_${today} ./cuBench 

# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all -s 10 -o profile_${today} ./cuBench 
# sudo /usr/local/cuda-12.2/bin/ncu --target-processes all --csv ./cuBench 

cd ..

# to get the profile file from your ssh client side follow this sample command line:
# scp -o "ProxyJump riviere-a-2@bastion-in.univ-nantes.fr,riviere-a-2@srv-bastion-pers.iut-nantes.univ-nantes.prive" ari@172.21.176.253:/home/ari/dev/IACLIB/ncu-profile.txt ./