# python -m minisweagent.se.evaluate /data/harry/mini-se-agent/trajectories/se_full_20251209_165234 \
#     --by-index \
#     --dataset princeton-nlp/SWE-bench_Verified \
#     --split train \
#     --conda-env mini-se

# python -m minisweagent.se.evaluate /data/harry/mini-se-agent/trajectories/se_full_20251211_133246 \
#     --by-index \
#     --max-workers 20

python -m minisweagent.se.eval.evaluate /data/harry/mini-se-agent/trajectories/se_full_verified_20251216_230938 \
    --dataset princeton-nlp/SWE-bench_Verified \
    --split test \
    --max-workers 8 \
    --by-index 


python3 analyze_eval_results.py  \
    --dir /data/harry/mini-se-agent/trajectories/se_full_verified_20251212_223437 \
    --max-reports 20 