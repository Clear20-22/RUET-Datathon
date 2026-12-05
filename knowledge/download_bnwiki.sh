#!/bin/sh
# Bangla Wikipedia (CC BY-SA 4.0) from the Hugging Face dataset wikimedia/wikipedia, config 20231101.bn
set -e
cd "$(dirname "$0")" && mkdir -p raw_bnwiki
for i in 00000 00001; do
  curl -L -o raw_bnwiki/train-$i-of-00002.parquet \
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.bn/train-$i-of-00002.parquet"
done
# then: python ../kaggle/kb.py build raw_bnwiki kb_leads.parquet
