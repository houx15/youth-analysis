#!/bin/bash
#SBATCH --job-name=aiinspect
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=4:00:00
#SBATCH --output=job.%j.aiinspect.out
#SBATCH --mail-type=END
#SBATCH --mail-user=houyx15@gmail.com

# AI关键词 V2 人工检查：把重复文本最多的组、发帖最多的用户的全部 AI 帖子、被删除的 sora 帖子样本
# 打印到作业日志（job.<id>.aiinspect.out）。日志含微博正文，只在服务器上查看，不写入任何 JSON。
#
# Usage:
#   sbatch slurm/ai_weibo_inspect.slurm
#   DATES=2024-08-10 sbatch slurm/ai_weibo_inspect.slurm

source ~/.bashrc
conda activate opinion

python -u ai_weibo_pilot.py inspect --dates "${DATES:-2024-06-10,2025-03-01}"
