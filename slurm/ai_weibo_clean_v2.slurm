#!/bin/bash
#SBATCH --job-name=aiclean
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=job.%j.aiclean.out
#SBATCH --mail-type=END
#SBATCH --mail-user=houyx15@gmail.com

# 微博 AI 帖子 V2 清洗：ID 去重 -> 大陆 IP -> 同用户重复 -> 多用户复制粘贴 -> 疑似机器人（>10 条/天）。
# 输入 ai_attitudes/ai_weibo_text_v2/（39 个日期，约 56 万条）；
# 输出 ai_attitudes/ai_weibo_clean_v2/main/（主样本）、flags.parquet、report/（只有计数，可下载）。
# 预计几分钟。
#
# Usage:
#   sbatch slurm/ai_weibo_clean_v2.slurm

source ~/.bashrc
conda activate opinion

python -u ai_weibo_clean_v2.py run
