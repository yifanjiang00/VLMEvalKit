/home/jiangyifan/miniconda3/envs/vlmevalkit/bin/torchrun \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=$GPU \
  --master_port=29501 \
  run.py \
  --data AI2D_TEST ChartQAPro DocVQA_VAL HRBench4K HRBench8K InfoVQA_VAL MMStar OCRBench TextVQA_VAL VStarBench \
  --model Qwen2.5-VL-3B-Instruct_sft_vgr_withimage \
  --verbose