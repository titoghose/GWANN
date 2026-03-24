seeds=(0 4250 937 89 172 37 363 281 142 7282)
seed=${seeds[0]}
# chroms=(21 19 17 15 13 11 9 7 5 3 1)
chroms=(22 20 18 16 14 12 10 8 6 4 2)
group_size=10
exp_name=$1
log_folder=$2

export TORCH_SEED=$seed
export GROUP_SEED=$seed
export GROUP_SIZE=$group_size
time python cov_model.py --label FH_AD > "./Runs/cov"$seed".txt" 2>&1

for chrom in ${chroms[@]}
do
    chrom_log_folder=$log_folder"/chr"$chrom"_"$seed
    # mv $chrom_log_folder $log_folder
    export TORCH_SEED=$seed
    export GROUP_SEED=$seed
    export GROUP_SIZE=$group_size
    time python run_genes.py --label FH_AD --chrom $chrom > "./Runs/chr"$chrom"_"$seed".txt" 2>&1
    time python dummy_genes.py --label FH_AD > "./Runs/dummy"$seed".txt" 2>&1
    mv $log_folder $chrom_log_folder
done