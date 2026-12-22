# Source at the repository root in the sage environment.
export PYTHONPATH="$PWD/eval/sweep/checkpoint_600_h11_50/scripts/solver_bootstrap:$PWD:$PWD/eval/sweep/icml_permutation_20261220/scripts:$PWD/eval/sweep/multi_objective_prior_20261129/scripts"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export CY_EVAL_MOSEK_NUM_THREADS=1 CYTOOLS_REGULARITY_BACKEND=mosek MOSEKLM_LICENSE_FILE="${MOSEKLM_LICENSE_FILE:-$HOME/mosek/mosek.lic}" WANDB_MODE=disabled
study=eval/sweep/face_quota_20261221
multi=eval/sweep/multi_objective_prior_20261129
mkdir -p "$study"/{logs,results}
