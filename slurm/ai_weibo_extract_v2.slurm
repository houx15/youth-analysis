#!/bin/bash
#SBATCH --job-name=aiextract
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH --array=1-39%8
#SBATCH --output=job.%A_%a.aiextract.out
#SBATCH --mail-type=END
#SBATCH --mail-user=houyx15@gmail.com

# AI 帖子 V2 全量提取：每个数组任务处理一个采样日（共 39 个，含 2024-02-29 / 2024-10-02 两个替代日）。
# 输出 ai_attitudes/ai_weibo_text_v2/{date}.parquet 与 manifest_{date}.json；不按 IP/机器人过滤。
# 单日约 30-40 分钟（试点：2024-06-10 27 分钟，2025-03-01 37 分钟）；%8 = 最多同时 8 个任务。
#
# Usage:
#   python ai_weibo_extract_v2.py list_dates        # 查看 1..39 对应的日期
#   sbatch slurm/ai_weibo_extract_v2.slurm
#   sbatch --array=7 slurm/ai_weibo_extract_v2.slurm   # 只重跑第 7 个日期

source ~/.bashrc
conda activate opinion

python -u ai_weibo_extract_v2.py run --date_index "${SLURM_ARRAY_TASK_ID}"
