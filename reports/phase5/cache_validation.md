# Phase 5B Cache Validation

Each available backend is computed once into a run-specific cache and then loaded back from disk. Cache entries are keyed by sequence-content SHA-256 hash (never row index) with a required provenance sidecar - see `src/embedding_cache.py`.

```
backend,status,cache_path,first_run_created_cache,second_run_loaded_cache,cache_identical,cache_first_run_seconds,cache_second_run_seconds,skip_reason
esm2,validated,D:\BIOINFORMATICS\HACKATHON\SEPIQ 2026 Challenge\SEPIQ-2026-VHH-Epitope-Prediction\data\processed\embeddings\phase5b_validation\subset_20_20260811_225632\esm2.npy,True,True,True,5.684259400004521,0.01420109998434782,
prott5,skipped,,False,False,,,,sentencepiece unavailable: ModuleNotFoundError: No module named 'sentencepiece'
antiberty,skipped,,False,False,,,,antiberty unavailable: ModuleNotFoundError: No module named 'antiberty'
```
