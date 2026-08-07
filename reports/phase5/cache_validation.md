# Phase 5B Cache Validation

Each available backend is computed once into a run-specific cache and then loaded back from disk.

```
backend,status,cache_path,first_run_created_cache,second_run_loaded_cache,cache_identical,cache_first_run_seconds,cache_second_run_seconds,skip_reason
esm2,skipped,,False,False,,,,transformers unavailable: ModuleNotFoundError: No module named 'transformers'
prott5,skipped,,False,False,,,,transformers unavailable: ModuleNotFoundError: No module named 'transformers'
antiberty,skipped,,False,False,,,,antiberty unavailable: ModuleNotFoundError: No module named 'antiberty'
```
