#!/bin/bash
#SBATCH --job-name=ainobot
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=2:00:00
#SBATCH --output=job.%j.ainobot.out
#SBATCH --mail-type=END
#SBATCH --mail-user=houyx15@gmail.com

# 机器人过滤稳健性检验（第 1 步，共 3 步）：写出不做机器人过滤的微博样本（ID 去重 + 大陆 IP，不删疑似机器人）。
# 输入 ai_attitudes/ai_weibo_text_v2/（与 ai_weibo_clean_v2.slurm 相同）；
# 输出 ai_attitudes/ai_weibo_clean_v2/main_no_bot_filter/；不改动 main/、flags.parquet、report/。
# 预计几分钟。日志末尾应显示"比 main 多 2152 条"。
# 第 2 步（打标签，需联网，login 节点直接跑）：ai-attitudes-social-media/scripts/weibo_no_bot_label.sh
# 第 3 步（聚合）：ai-attitudes-social-media/slurm/weibo_no_bot_stage2.slurm
#
# Usage:
#   sbatch slurm/ai_weibo_no_bot_variant.slurm

source ~/.bashrc
conda activate opinion

python -u ai_weibo_clean_v2.py export_variant --name main_no_bot_filter
