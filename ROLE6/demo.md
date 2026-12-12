# Role 6 presentation outline

1. Introduce the research questions and Role 1's chronological split. Identify the repository records and the external Elliptic inputs.
2. Explain the sequential reference, node-parallel OpenMP kernels, and MPI time-step assignment. Run the reference suite and show its fixture, oracle and determinism checks.
3. Run `python3 ROLE6/evidence.py --out results/role6/audit.json`. Show the metadata checks and the pending entries for CPU benchmarks and Role 5.
4. Use the README's temporary input to show the checker detecting missing CPU provenance.
5. Regenerate the figures and trace a test metric and a selected epoch to the archived Role 4 JSON using the claims table.
6. Run `bash ROLE6/smoke_test.sh`. Show seed, thread configuration, 2,000-row parity, and output hashes.
7. Discuss what the one-seed GPU results support, the absent cluster scaling evidence, and the paired experiment required to assess feature augmentation.
