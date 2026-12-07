#!/bin/bash
#SBATCH --job-name=aipilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=4:00:00
#SBATCH --mem=64G
#SBATCH --output=job.%j.aipilot.out
#SBATCH --mail-type=end
#SBATCH --mail-user=2401111059@stu.pku.edu.cn

# AI关键词 V2 试点检查：在少数几天上统计 region_name（IP属地）取值、V1/V2 词表命中差异、
# 每词命中数、每用户日发帖量与重复内容分布。只输出聚合计数，不含正文和用户ID。
# 输入: ~/cleaned_weibo_data/{date}.parquet.temp_*
# 输出: ai_attitudes/pilot/pilot_{date}.json
#
# Usage:
#   sbatch slurm/ai_weibo_pilot.slurm
#   DATES=2024-08-10,2025-01-20 sbatch slurm/ai_weibo_pilot.slurm   # 其他日期（环境变量随作业传入）

set -euo pipefail

source ~/miniconda3/etc/profile.d/conda.sh
conda activate opinion

python ai_weibo_pilot.py run --dates "${DATES:-2024-06-10,2025-03-01}"
