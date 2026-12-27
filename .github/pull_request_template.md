## Summary

- What does this PR change and why?
- Related issue (if any): `#`

## Verification

- [ ] CPU unit tests pass (`ctest --test-dir build-cpu --output-on-failure`)
- [ ] GPU tests / greedy parity pass (if touching kernels, models, loaders, or scheduler)
- [ ] CUDA kernels compile cleanly across `sm_80`–`sm_120` (Hopper/Blackwell PTX guarded)
- [ ] No private hostnames, LAN IPs, local paths, or untracked logs included
- [ ] Third-party attribution added to `THIRD_PARTY.md` (if adapting external code/kernels)

## Benchmark Receipt (for performance PRs)

<!-- Paste `python3 tools/bench_standard.py --compare base.json new.json` output, GPU/OS/flags, and confirm matching `text_sha256` hashes. If you don't have hardware to benchmark on, note that here. -->
