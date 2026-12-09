#!/bin/bash
# Equivalence tests: derivative Gray-code FES vs naive, n=12..20
cd /mnt/c/REPOS/pq-mining

BINARY=./build/mq/mq_fes_linux
LOG=./logs/mq/c_fes_equivalence_r2.log

echo "=== C FES equivalence tests (derivative Gray-code vs naive) ===" > $LOG
echo "WSL gcc 15.2, -O3 -march=native" >> $LOG
echo "" >> $LOG

echo "--- n=12, 500 systems ---" >> $LOG
$BINARY --equivalence 12 500 >> $LOG 2>&1
echo "" >> $LOG

echo "--- n=14, 300 systems ---" >> $LOG
$BINARY --equivalence 14 300 >> $LOG 2>&1
echo "" >> $LOG

echo "--- n=16, 200 systems ---" >> $LOG
$BINARY --equivalence 16 200 >> $LOG 2>&1
echo "" >> $LOG

echo "--- n=18, 100 systems ---" >> $LOG
$BINARY --equivalence 18 100 >> $LOG 2>&1
echo "" >> $LOG

echo "--- n=20, 50 systems ---" >> $LOG
$BINARY --equivalence 20 50 >> $LOG 2>&1
echo "" >> $LOG

echo "Total systems checked: 1150" >> $LOG
echo "EQ_DONE"
