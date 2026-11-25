# Measured results (final)

### Q2 - GPU strategies (mean over repeats)

| strategy | runs | makespan_s | avg_waiting_s | avg_turnaround_s | high_prio_avg_turnaround_s | gpu_delta_peak_mb | makespan_std | process_startup_s |
|---|---|---|---|---|---|---|---|---|
| sequential-fcfs-1 | 3 | 21.12 | 10.79 | 15.01 | 15.97 | 1270.53 | 0.7 |  |
| sequential-priority-1 | 3 | 20.79 | 6.53 | 10.68 | 3.3 | 1272.7 | 0.61 |  |
| sequential-sjf-1 | 3 | 20.9 | 5.25 | 9.43 | 3.32 | 1271.7 | 0.56 |  |
| thread-fcfs-5 | 3 | 18.5 | 0.0 | 14.54 | 13.96 | 2881.33 | 0.76 |  |
| thread-priority-5 | 3 | 18.38 | 0.0 | 14.35 | 12.84 | 2863.33 | 0.85 |  |
| thread-priority-2 | 3 | 18.78 | 4.16 | 11.13 | 7.2 | 2050.0 | 0.61 |  |
| process-priority-2 | 3 | 24.72 | 4.25 | 13.75 | 3.8 | 2175.6 | 0.29 | 14.13 |
| process-priority-3 | 3 | 23.22 | 2.65 | 13.39 | 6.61 | 2863.63 | 0.42 | 15.49 |

### Q2 - CPU strategies (mean over repeats)

| strategy | makespan_s | high_prio_avg_turnaround_s | avg_turnaround_s | makespan_std |
|---|---|---|---|---|
| sequential-fcfs-1 | 37.79 | 29.84 | 28.51 | 0.56 |
| thread-fcfs-3 | 34.71 | 9.98 | 18.44 | 0.78 |
| process-fcfs-3 | 35.13 | 9.72 | 18.2 | 0.42 |
| process-fcfs-6 | 47.52 | 7.53 | 20.05 | 0.95 |

### Q2 - per-task duration on the GPU (s, mean); shows slowdown under sharing

| name | sequential-fcfs-1 | sequential-priority-1 | sequential-sjf-1 | thread-fcfs-5 | thread-priority-5 | thread-priority-2 | process-priority-2 | process-priority-3 |
|---|---|---|---|---|---|---|---|---|
| infer_batch_resnet18 | 2.13 | 2.12 | 2.13 | 9.42 | 7.3 | 2.28 | 3.67 | 6.25 |
| infer_offline_resnet18 | 3.97 | 4.01 | 3.92 | 9.81 | 10.61 | 4.01 | 9.96 | 12.67 |
| infer_realtime_mobilenet | 2.33 | 2.36 | 2.37 | 18.49 | 18.38 | 12.12 | 3.93 | 6.96 |
| train_mobilenet | 3.33 | 3.24 | 3.32 | 17.87 | 18.02 | 6.57 | 9.15 | 10.9 |
| train_resnet18 | 9.33 | 9.03 | 9.12 | 17.11 | 17.41 | 9.9 | 20.77 | 16.95 |

### Q3 - batch size (ResNet-18 training)

| variant | duration_s | peak_alloc_mb | peak_reserved_mb | throughput_img_s | accuracy |
|---|---|---|---|---|---|
| batch=8 | 7.78 | 374.7 | 436.0 | 209.03 | 0.86 |
| batch=16 | 6.66 | 529.3 | 668.0 | 244.13 | 0.84 |
| batch=32 | 6.17 | 867.1 | 1264.0 | 263.37 | 0.89 |
| batch=64 | 5.86 | 1555.23 | 2614.0 | 277.4 | 0.9 |

### Q3 - precision, training (2 epochs)

| variant | duration_s | peak_alloc_mb | throughput_img_s | accuracy |
|---|---|---|---|---|
| resnet18, fp32 | 6.19 | 867.1 | 262.87 | 0.91 |
| resnet18, amp_fp16 | 3.81 | 591.1 | 426.97 | 0.84 |
| mobilenet_v3_small, fp32 | 2.3 | 527.1 | 709.77 | 0.51 |
| mobilenet_v3_small, amp_fp16 | 6.72 | 298.4 | 548.07 | 0.56 |

### Q3 - precision, inference (10 passes)

| variant | duration_s | peak_alloc_mb | throughput_img_s | accuracy |
|---|---|---|---|---|
| resnet18, fp32 | 2.03 | 471.9 | 886.53 | 0.92 |
| resnet18, amp_fp16 | 1.36 | 318.8 | 1319.4 | 0.92 |
| mobilenet_v3_small, fp32 | 0.74 | 166.9 | 2440.27 | 0.84 |
| mobilenet_v3_small, amp_fp16 | 1.79 | 116.2 | 2364.3 | 0.84 |

### Q3 - inference grad mode (outputs kept)

| variant | peak_alloc_mb | duration_s |
|---|---|---|
| autograd (no guard) | 2062.6 | 0.12 |
| no_grad | 224.1 | 0.11 |
| inference_mode | 224.1 | 0.11 |

### Q3 - caching allocator

| variant | per_alloc_us | cudaMalloc_calls | allocated_after_mb | reserved_after_mb | inactive_split_mb |
|---|---|---|---|---|---|
| caching allocator (reuse) | 193.77 | 1.0 |  |  |  |
| empty_cache after each free | 1503.47 | 200.0 |  |  |  |
| after task, cache kept |  |  | 17.2 | 1256.0 | 16.8 |
| after release_gpu_memory() |  |  | 0.0 | 0.0 |  |

### Q3 - result cache hit ratio (simulated, Zipf requests)

| capacity | FIFO | LRU | OPT |
|---|---|---|---|
| 8.0 | 0.258 | 0.302 | 0.519 |
| 16.0 | 0.378 | 0.432 | 0.636 |
| 32.0 | 0.511 | 0.57 | 0.748 |
| 64.0 | 0.682 | 0.724 | 0.851 |
| 128.0 | 0.859 | 0.876 | 0.909 |

### Q3 - result cache, real run

| variant | duration_s | gpu_inferences | hit_ratio | avg_latency_ms | wrong_answers |
|---|---|---|---|---|---|
| no cache | 12.502 | 2000.0 | 0.0 | 6.251 | 0.0 |
| FIFO-32 | 6.011 | 977.0 | 0.511 | 3.005 | 0.0 |
| LRU-32 | 5.234 | 859.0 | 0.57 | 2.617 | 0.0 |

### Q3 - avoiding recomputation of frozen-backbone features

| variant | duration_s | peak_alloc_mb | accuracy | backbone_passes |
|---|---|---|---|---|
| full fine-tune, 3 ep | 9.06 | 875.9 | 0.89 |  |
| frozen, recompute every epoch, 3 ep | 2.9 | 490.1 | 0.88 | 3.0 |
| frozen, cached features, 3 ep | 1.23 | 490.8 | 0.87 | 1.0 |
| frozen, cached features, 30 ep | 1.85 | 490.8 | 0.9 | 1.0 |

### Q3 - 5 concurrent threads: precision policy

| variant | duration_s | gpu_delta_peak_mb | peak_reserved_mb | high_prio_avg_turnaround_s |
|---|---|---|---|---|
| thread x5, fp32 | 18.54 | 2882.67 | 2862.0 | 12.79 |
| thread x5, amp_all | 14.36 | 1641.33 | 1638.67 | 7.16 |
| thread x5, amp_selective | 12.55 | 2018.0 | 2018.0 | 8.53 |

### Q4 - admission control

| variant | makespan_s | high_prio_avg_turnaround_s | avg_turnaround_s | gpu_delta_peak_mb | admission_max_in_use_mb | failed_or_rejected | statuses |
|---|---|---|---|---|---|---|---|
| unguarded thread x5 | 18.69 | 12.83 | 14.28 | 2924.0 |  | 0.0 |  |
| admission slots=5 budget=2000MB | 18.07 | 10.79 | 12.54 | 2034.0 | 1936.0 | 0.0 |  |
| admission slots=2 (plain semaphore) | 18.7 | 7.39 | 11.1 | 2066.0 | 1894.0 | 0.0 |  |
| admission + oversize task | 18.18 | 11.0 | 10.55 | 2184.0 | 1936.0 | 1.0 | train_resnet18_bs256=rejected |

### Q4 - OOM recovery

| variant | final_status | final_device | final_batch | fallback | attempts | total_s |
|---|---|---|---|---|---|---|
| cap 750 MB: smaller batch succeeds | ok | cuda | 16.0 | smaller_batch | gpu bs=128: oom → gpu bs=64: oom → gpu bs=32: oom → gpu bs=16: ok | 2.12 |
| cap 150 MB: GPU impossible -> CPU | ok | cpu | 4.0 | cpu | gpu bs=128: oom → gpu bs=64: oom → gpu bs=32: oom → gpu bs=16: oom → gpu bs=8: oom → gpu bs=4: oom → cpu bs=4: ok | 7.16 |

### Q4 - inference server (producer/consumer)

| variant | requests | answered | lost | throughput_req_s | batches | p50_latency_ms | p95_latency_ms | ok | corrupt_input | invalid_input | invalid_output | fp32_fallback | cpu_fallback | clean_accuracy | producer_blocked_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max_batch=1 | 400.0 | 400.0 | 0.0 | 157.6 | 400.0 | 177.06 | 333.88 | 381.0 | 9.0 | 10.0 | 0.0 | 5.0 | 3.0 | 0.91 | 0.63 |
| max_batch=16 | 400.0 | 400.0 | 0.0 | 227.1 | 123.0 | 19.7 | 116.29 | 381.0 | 9.0 | 10.0 | 0.0 | 5.0 | 9.0 | 0.91 | 0.01 |

### Q4 - injected failures in the process pool

| variant | fault | status | worker | error | skip_reasons |
|---|---|---|---|---|---|
| train_resnet18 |  | ok | 0.0 |  |  |
| crash_worker | crash | worker_crashed | 1.0 | exit code 3 |  |
| train_mobilenet |  | ok | 0.0 |  |  |
| infer_batch_resnet18 |  | ok | 0.0 |  |  |
| train_corrupt_batch | corrupt_batch | ok_with_skips | 0.0 |  | step 2: bad shape (32, 3, 100, 224) |
| train_nan_loss | nan_loss | invalid_data | 0.0 | non-finite loss at step 2 |  |
| SUMMARY |  | 2 not ok |  | worker_restarts=1, makespan=2.263s |  |

### I/O - reading and decoding images vs loading the tensor cache

| split | images | skipped | raw_read_s | raw_decode_resize_s | raw_total_s | cache_load_s | speedup_x | cache_mb |
|---|---|---|---|---|---|---|---|---|
| train | 813 | 0 | 0.222 | 3.214 | 3.436 | 0.073 | 46.8 | 116.8 |
| test | 180 | 0 | 0.054 | 0.948 | 1.002 | 0.022 | 45.4 | 25.9 |
