# Clean Linux build/run environment for the pipeline.
# Ubuntu 24.04 ships GCC 13 and Open MPI 4.1.6, the same MPI version as the
# cluster module Role 4 used (OpenMPI/4.1.6-GCC-13.2.0), and it is the setup
# Role 6 used for the independent runs.
#
#   docker build -t hpc-pipeline env
#   docker run --rm -v "$PWD:/src:ro" hpc-pipeline bash /src/src/pipeline/clean_run.sh /src
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git ca-certificates python3 python3-venv \
        openmpi-bin libopenmpi-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-torch.txt /opt/env/
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r /opt/env/requirements.txt \
    && /opt/venv/bin/pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        -r /opt/env/requirements-torch.txt \
    && /opt/venv/bin/pip freeze > /opt/env/pip-freeze.txt

# mpirun refuses to start as root inside a container unless told it is fine.
ENV PATH=/opt/venv/bin:$PATH \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
WORKDIR /work
