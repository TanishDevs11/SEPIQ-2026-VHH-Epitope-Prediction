# Phase 5B Backend Summary

Phase 5B validates embedding backend loading, subset encoding, runtime and memory measurement, and cache behavior. Embeddings are CDR3+whole-sequence pooled (README.md P1); this is an infrastructure self-test, not the scientific PLM-vs-handcrafted comparison (see `src/embedding_benchmark.py` and `reports/Phase5_Report.md` for that).

## Backend Results

```
backend,status,subset_size,embedding_dimension,output_shape,total_runtime_seconds,mean_runtime_per_sequence_seconds,model_load_seconds,encode_runtime_seconds,peak_ram_mb,peak_gpu_memory_mb,cache_hits,cache_misses,cache_first_run_seconds,cache_second_run_seconds,cache_identical,skip_reason
esm2,validated,20,1280,20x1280,8.787815899995621,0.28407943500205873,3.0877637999947183,5.681588700041175,1987.0234375,,1,1,5.684259400004521,0.01420109998434782,True,
prott5,skipped,20,2048,,,,,,,,0,0,,,,sentencepiece unavailable: ModuleNotFoundError: No module named 'sentencepiece'
antiberty,skipped,20,1024,,,,,,,,0,0,,,,antiberty unavailable: ModuleNotFoundError: No module named 'antiberty'
```
