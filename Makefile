# Top-level build (Role 5).
# This only calls the Role 2 and Role 3 Makefiles with their own flags, so the
# compiled programs are the same ones the owners test. Override CC, MPICC,
# OMPFLAGS or OMPLIBS on the command line exactly as ROLE3/README.md shows.
#
#   make            reference + OpenMP (+ MPI when mpicc is found)
#   make test       Role 2 suite, Role 1 evaluation tests, Role 5 interface tests
#   make smoke      end-to-end smoke test on a synthetic graph
#   make pipeline   full pipeline on Role 1's files in data/

PYTHON ?= python3
MPICC  ?= mpicc

all: reference openmp mpi

reference:
	$(MAKE) -C src/reference graphfeat

openmp:
	$(MAKE) -C ROLE3 openmp_graphfeat

mpi:
	@if command -v $(MPICC) >/dev/null 2>&1; then \
		$(MAKE) -C ROLE3 mpi_graphfeat; \
	else \
		echo "mpicc not found: skipping ROLE3/mpi_graphfeat (load an MPI module, see ROLE5/env/modules.sh)"; \
	fi

test: reference
	bash tests/run_tests.sh
	$(PYTHON) -m pytest -q data/test_evaluate.py ROLE5/test_role5.py

smoke: all
	bash ROLE5/smoke_test.sh

pipeline: all
	bash ROLE5/pipeline.sh --data data --elliptic

clean:
	$(MAKE) -C src/reference clean
	$(MAKE) -C ROLE3 clean

.PHONY: all reference openmp mpi test smoke pipeline clean
