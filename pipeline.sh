#!/bin/bash

# ================= 配置区域 =================
# 1. 训练配置
TRAIN_CFG="./models/yolov5s-FasterNet+RFCBAMConv.yaml"
DATA_YAML="./data/wb.yaml"
EPOCHS=300
IMGSZ=1024
RUN_NAME="test_pipeline"

# 2. 推理评估配置
INF_SOURCE="../dataset/dataset_yolo/test.txt"  # 建议推理 test.txt 验证泛化性
CLASS_MAP="./scripts/class_mapping.json"
CSV_NAME="eval_results_${RUN_NAME}.csv"

# 3. 路径自动计算
WEIGHTS_PATH="./runs/train/${RUN_NAME}/weights/best.pt"
# ===========================================

# 第一步：开始训练
echo "Step 1: 正在开始训练任务 [${RUN_NAME}]..."
python train.py \
    --cfg "$TRAIN_CFG" \
    --data "$DATA_YAML" \
    --epochs "$EPOCHS" \
    --imgsz "$IMGSZ" \
    --name "$RUN_NAME" \
    --exist-ok

# 检查训练是否成功退出 ($? 是上一个命令的退出状态，0代表成功)
if [ $? -eq 0 ]; then
    echo "✅ 训练完成！检测到权重文件：$WEIGHTS_PATH"
    
    # 第二步：自动执行大图推理评估
    echo "Step 2: 正在启动大图自动化推理与指标统计..."
    
    # 强制设置环境补丁，防止推理报错
    export PROJ_LIB=/opt/conda/share/proj
    
    python inference.py \
        --weights "$WEIGHTS_PATH" \
        --source "$INF_SOURCE" \
        --class-map "$CLASS_MAP" \
        --data "$DATA_YAML" \
        --imgsz "$IMGSZ" \
        --half \
        --out-csv "$CSV_NAME"
        
    if [ $? -eq 0 ]; then
        echo "🎊 所有任务已完成！指标结果已保存至: $CSV_NAME"
    else
        echo "❌ 大图推理过程出现错误，请检查日志。"
    fi

else
    echo "❌ 训练任务中断或失败，跳过推理环节。"
    exit 1
fi