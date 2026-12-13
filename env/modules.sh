# Toolchain for SciTech. Source it before building or submitting:
#   source env/modules.sh
#
# OpenMPI/4.1.5-GCC-12.3.0 is the module in the course's Slurm example, and it
# brings GCC 12.3.0, the compiler slurm/role2_reference.sbatch and
# ROLE3/role3_bench.sbatch already load. So the reference, OpenMP and MPI
# programs are all built by one compiler with one MPI. Role 4's GNN jobs keep
# OpenMPI/4.1.6-GCC-13.2.0, which matches the Open MPI inside their container.
# Override MPI_MODULE if `module avail OpenMPI` shows other names.
MPI_MODULE="${MPI_MODULE:-OpenMPI/4.1.5-GCC-12.3.0}"
PYTHON_MODULE="${PYTHON_MODULE:-}"

if type module >/dev/null 2>&1; then
    module load "$MPI_MODULE"
    [[ -z "$PYTHON_MODULE" ]] || module load "$PYTHON_MODULE"
else
    echo "modules.sh: no module command here, using the compilers on PATH" >&2
fi
export MPI_MODULE PYTHON_MODULE
export CC="${CC:-gcc}" MPICC="${MPICC:-mpicc}"
# Role 4's runs launched Open MPI through srun with PMIx. `srun --mpi=list`
# shows what the cluster offers if this needs changing.
export SLURM_MPI_TYPE="${SLURM_MPI_TYPE:-pmix}"

# Cluster admin's fix for segfaults in multi-node MPI jobs (Dec 2026): use the
# ob1 messaging layer with shared memory inside a node and TCP between nodes.
# Must be set before srun. Inter-node traffic then goes over TCP, so note it
# when reading MPI communication times. Set either variable before sourcing
# this file to override it.
export OMPI_MCA_pml="${OMPI_MCA_pml:-ob1}"
export OMPI_MCA_btl="${OMPI_MCA_btl:-self,vader,tcp}"
