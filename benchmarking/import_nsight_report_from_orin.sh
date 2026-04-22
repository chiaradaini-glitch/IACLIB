#/bin/bash

# import all report

remoteInputPath="/home/ari/dev/IACLIB/benchmarking/benchmarks_results"
localOutputPath="./"

while getopts "ip:op:" opt; do
  case $opt in
    ip)
      remoteInputPath=$OPTARG
      ;;
    op)
      localOutputPath=$OPTARG
      ;;
    \?)
      echo "Option invalide : -$OPTARG" >&2
      ;;
  esac
done


#  from outside university network
# scp -r -o "ProxyJump riviere-a-2@bastion-in.univ-nantes.fr,riviere-a-2@srv-bastion-pers.iut-nantes.univ-nantes.prive" ari@172.21.176.253:/home/ari/dev/IACLIB/build/profile*.ncu-rep ./profiles/
# scp -r -o "ProxyJump riviere-a-2@bastion-in.univ-nantes.fr,riviere-a-2@srv-bastion-pers.iut-nantes.univ-nantes.prive" ari@172.21.176.253:$remoteInputPath $localOutputPath

#  from inside UI
scp -r ari@172.21.176.253:$remoteInputPath $localOutputPath
