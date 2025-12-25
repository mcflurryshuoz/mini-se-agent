# python -m minisweagent.se.evaluate /data/harry/mini-se-agent/trajectories/se_full_20251209_165234 \
#     --by-index \
#     --dataset princeton-nlp/SWE-bench_Verified \
#     --split train \
#     --conda-env mini-se

# python -m minisweagent.se.evaluate /data/harry/mini-se-agent/trajectories/se_full_20251211_133246 \
#     --by-index \
#     --max-workers 20

python -m minisweagent.se.eval.evaluate /data/harry/mini-se-agent/trajectories/se_full_verified_20251223_010640 \
    --dataset princeton-nlp/SWE-bench_Verified \
    --split test \
    --max-workers 8 \
    --by-index 


python3 analyze_eval_results.py  \
    --dir /data/harry/mini-se-agent/trajectories/se_repeat_only_20251216_233619 \
    --last-k 8

python -m minisweagent.se.eval.analyze_resolved /data/harry/mini-se-agent/trajectories/se_full_verified_20251223_010640  --k 8