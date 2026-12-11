#!/bin/bash
#SBATCH --job-name=ainobot
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --output=job.%j.ainobot.out
#SBATCH --mail-type=END
#SBATCH --mail-user=houyx15@gmail.com

# 机器人过滤稳健性检验（第 1 步，共 3 步）：写出不做机器人过滤的微博样本（大陆 IP，ID 去重）。
# 输入 ai_attitudes/ai_weibo_text_v2/；输出 ai_attitudes/ai_weibo_clean_v2/main_no_bot_filter/{date}.parquet
# 不改动 main/、flags.parquet、report/。几分钟。日志末尾应显示"比 main 多 2152 条"。
# 第 2 步（打标签，需联网，login 节点 tmux）：ai-attitudes-social-media/scripts/weibo_no_bot_label.sh
# 第 3 步（聚合）：ai-attitudes-social-media/slurm/weibo_no_bot_stage2.slurm
#
# Usage:
#   git pull
#   sbatch slurm/ai_weibo_no_bot_variant.slurm

source ~/.bashrc
conda activate opinion
set -euo pipefail

python -u ai_weibo_clean_v2.py export_variant --name main_no_bot_filter
