#!/usr/bin/env bash
# creat a foler named "out_slurm" to store the output files of slurm
mkdir -p out_slurm

useSAweight_Vec=(False) #(True, False)
useSOAP_Vec=(False) #(True, False)
modelName_Vec=("ArGEnT_cross" "ArGEnT_self" "ArGEnT_hybrid") #"ArGEnT_cross" "ArGEnT_self" "ArGEnT_hybrid" "Transolver" "TransolverPlus" ) # "PointDeepONet" "Transolver" "TransolverPlus" "standardDeepONet")
id_train_Vec=(0 1 2 3 4 5)
nRods_Vec=(5) #(1 3 5)

for modelName in ${modelName_Vec[@]}; do
for useSAweight in ${useSAweight_Vec[@]}; do
for useSOAP in ${useSOAP_Vec[@]}; do
for id_train in ${id_train_Vec[@]}; do
for nRods in ${nRods_Vec[@]}; do
for repeatID in $(seq $1 $2);do
        str="nRods=${nRods}_repeatID=${repeatID}_useSAweight=${useSAweight}_useSOAP=${useSOAP}_idTrain=${id_train}_modelName=${modelName}"
        sbatch -o "out_slurm/${str}.out"  -p $3 run.sh $repeatID ${useSAweight} ${useSOAP} ${id_train} ${modelName} ${nRods}
        sleep 1
done
done
done
done
done
done

