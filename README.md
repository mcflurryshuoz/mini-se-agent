# 使用
```
# 环境安装
conda create -n mini-se python=3.11
cd mini-se-agent
pip install -r requirements.txt
pip install -e .

# 评估环境配置
cd ..
git clone https://github.com/SWE-bench/SWE-bench.git
conda create -n swebench python=3.10
cd SWE-bench
pip install -e .

cd ..
git clone https://github.com/SWE-bench/SWE-smith.git
conda create -n swesmith python=3.10
cd SWE-bench
pip install -e .

# self-evolve运行
sh run.sh
```

# 参数配置
配置文件都位于mini-se-agent/src/minisweagent/config/extra中。

# 评估
```
# swebench
python -m minisweagent.se.eval.evaluate <trajs_root> \
    --dataset princeton-nlp/SWE-bench_Verified \
    --split test \
    --max-workers 8 \
    --by-index 

# swesmith
python -m minisweagent.se.eval.evaluate <trajs_root> \
    --dataset swesmith \
    --split train \
    --max-workers 8 \
    --by-index  
```
