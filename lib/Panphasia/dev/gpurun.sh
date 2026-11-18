#!/bin/bash
# wait until no compute process is on the GPU, then run the command (GPU sharing rule: one GPU job at a time)
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 5; done
echo "[gpurun] start $(date +%T)"
cd /tmp && JULIA_CUDA_HARD_MEMORY_LIMIT=44GiB numactl --cpunodebind=6 ${MEMPOL:---preferred=6} "$@"
echo "[gpurun] exit $? $(date +%T)"
