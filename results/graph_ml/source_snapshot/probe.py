"""Check the CUDA and MPI runtime inside a Slurm allocation."""

import argparse
import json
import os
import socket
from collections import Counter

import numpy as np
import torch
from mpi4py import MPI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=["1", "2", "1+1", "2+1"])
    layout = parser.parse_args().layout
    expected_per_host = sorted(int(n) for n in layout.split("+"))
    comm = MPI.COMM_WORLD
    if comm.size != sum(expected_per_host):
        raise RuntimeError(f"Layout {layout} requires {sum(expected_per_host)} MPI ranks, got {comm.size}")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Rank {comm.rank} must see one CUDA device, got {torch.cuda.device_count()}")

    value = (torch.ones(1, device="cuda") * (comm.rank + 1)).cpu().numpy()
    reduced = np.empty_like(value)
    comm.Allreduce(value, reduced, op=MPI.SUM)
    expected = comm.size * (comm.size + 1) // 2
    if reduced.item() != expected:
        raise RuntimeError(f"Allreduce returned {reduced.item()}, expected {expected}")

    gpu = torch.cuda.get_device_properties(0)
    placement = comm.allgather({
        "rank": comm.rank,
        "host": socket.gethostname(),
        "gpu": gpu.name,
        "gpu_uuid": str(getattr(gpu, "uuid", "")),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    })
    if sorted(Counter(rank["host"] for rank in placement).values()) != expected_per_host:
        raise RuntimeError(f"Unexpected rank placement for {layout}: {placement}")
    gpu_ids = [(rank["host"], rank["gpu_uuid"]) for rank in placement if rank["gpu_uuid"]]
    if len(set(gpu_ids)) != len(gpu_ids):
        raise RuntimeError(f"Multiple ranks share a GPU: {placement}")

    if comm.rank == 0:
        print(json.dumps({
            "layout": layout,
            "allreduce_sum": reduced.item(),
            "mpi_library": MPI.Get_library_version().strip(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "placement": placement,
        }, indent=2))


if __name__ == "__main__":
    main()
