#!/bin/bash
# Benchmark script: derivative Gray-code FES, n=20..44
cd /mnt/c/REPOS/pq-mining

BINARY=./build/mq/mq_fes_linux
LOG=./logs/mq/c_fes_benchmarks_r2.log

echo "=== C FES benchmarks (derivative Gray-code, WSL gcc 15.2 -O3 -march=native) ===" > $LOG
echo "" >> $LOG

for n in 20 24 28 32 36 40 44; do
    echo "START n=$n at $(date)" >> $LOG
    $BINARY --bench $n >> $LOG 2>&1
    echo "END n=$n at $(date)" >> $LOG
    echo "" >> $LOG
done

echo "=== All benchmarks done at $(date) ===" >> $LOG
echo "BENCH_DONE"
