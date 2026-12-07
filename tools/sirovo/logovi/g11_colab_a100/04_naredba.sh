vllm serve /root/.cache/huggingface/hub/models--nvidia--Qwen3-8B-NVFP4/snapshots/ccd10a893cbca613259517c3efe08e151ddf2b8e --quantization modelopt_fp4 \
  --host 127.0.0.1 --port 8000 2>&1 | tee vllm.log
