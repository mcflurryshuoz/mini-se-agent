#!/bin/bash
# 批量拉取 swebench.txt 中的所有 Docker 镜像

while IFS= read -r line; do
    # 跳过空行
    if [ -z "$line" ]; then
        continue
    fi
    
    # 去掉行尾的换行符和空格
    line=$(echo "$line" | xargs)
    
    echo "Pulling $line..."
    docker pull "$line"
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully pulled $line"
    else
        echo "✗ Failed to pull $line"
    fi
    echo ""
done < swebench.txt

echo "All done!"

