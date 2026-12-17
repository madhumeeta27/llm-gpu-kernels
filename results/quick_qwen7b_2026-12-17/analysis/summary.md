## Correctness (final versions)

| model                              | backend   | style    |   versions |   build_pct |   correct_pct |   pass@1 |   pass@5 |
|:-----------------------------------|:----------|:---------|-----------:|------------:|--------------:|---------:|---------:|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | feedback |          6 |      66.667 |        16.667 |    0.167 |      nan |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    |          6 |     100     |        83.333 |    0.833 |      nan |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | numba     | feedback |          6 |      66.667 |         0     |    0     |      nan |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | numba     | plain    |          6 |      66.667 |         0     |    0     |      nan |

## Speed vs expert

| model                              | backend   | style    | kernel    |   correct_versions |   median_speed_ratio |   best_speed_ratio |   share_within_80pct_of_expert |
|:-----------------------------------|:----------|:---------|:----------|-------------------:|---------------------:|-------------------:|-------------------------------:|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | feedback | gemm      |                  1 |                0     |              0     |                              0 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    | gemm      |                  1 |                0     |              0     |                              0 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    | nbody     |                  1 |                0.315 |              0.315 |                              0 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    | spmv      |                  1 |                0.57  |              0.57  |                              0 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    | stencil2d |                  1 |                1.575 |              1.575 |                              1 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      | plain    | triad     |                  1 |                1.069 |              1.069 |                              1 |

## Feedback rounds

| model                              | backend   |   round |   correct_pct_this_round |   correct_pct_best_so_far |   median_best_speed_ratio_of_correct |
|:-----------------------------------|:----------|--------:|-------------------------:|--------------------------:|-------------------------------------:|
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      |       0 |                   83.333 |                    83.333 |                                 0.57 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | cuda      |       1 |                   16.667 |                    83.333 |                                 0.57 |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | numba     |       0 |                    0     |                     0     |                               nan    |
| Qwen/Qwen2.5-Coder-7B-Instruct-AWQ | numba     |       1 |                    0     |                     0     |                               nan    |

