#!/usr/bin/env bash
# Submit evaluation jobs for all models and id_train values
# Usage: bash eval.sh <repeatID> <partition>
# Creates one Slurm job per model×id_train combination

mkdir -p out_slurm

repeatID=$1
partition=$2

useSAweight=False
useSOAP=False
modelName_Vec=("Transolver" "TransolverPlus")
id_train_Vec=(0 1 2 3)

for modelName in ${modelName_Vec[@]}; do
for id_train in ${id_train_Vec[@]}; do
    str="eval_repeatID=${repeatID}_useSAweight=${useSAweight}_useSOAP=${useSOAP}_idTrain=${id_train}_modelName=${modelName}"
    sbatch -o "out_slurm/${str}.out" \
           -p ${partition} \
           eval_job.sh ${repeatID} ${useSAweight} ${useSOAP} ${id_train} ${modelName}
    sleep 0.5
done
done
