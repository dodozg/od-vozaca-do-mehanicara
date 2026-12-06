vllm serve ./SmolLM3-3B-FP8-Dynamic \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --tensor-parallel-size 1 \
  --api-key "$VLLM_API_KEY"
