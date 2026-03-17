### NCU profiling

```sh
ncu --set full --target-processes all -o ngram_profile python test_ngram_match_gpu.py
```
output files in `ngram_profile`


### profiling with paddle.profile

```sh
pytest test_performance.py
```

output files in `ngram_profile_gpu`


### Correctness test

```sh
pytest test_ngram_match_gpu.py
```