# Phase 5B Backend Summary

Phase 5B validates embedding backend loading, subset encoding, runtime and memory measurement, and cache behavior.

## Backend Results

```
backend,status,subset_size,embedding_dimension,output_shape,total_runtime_seconds,mean_runtime_per_sequence_seconds,model_load_seconds,encode_runtime_seconds,peak_ram_mb,peak_gpu_memory_mb,cache_hits,cache_misses,cache_first_run_seconds,cache_second_run_seconds,cache_identical,skip_reason
esm2,skipped,100,1280,,,,,,,,0,0,,,,transformers unavailable: ModuleNotFoundError: No module named 'transformers'
prott5,skipped,100,1024,,,,,,,,0,0,,,,transformers unavailable: ModuleNotFoundError: No module named 'transformers'
antiberty,skipped,100,512,,,,,,,,0,0,,,,antiberty unavailable: ModuleNotFoundError: No module named 'antiberty'
```
