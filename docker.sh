#!/bin/bash

# ================= 配置区域 =================
IMAGE_NAME="leadyolo:v1"  # 你的镜像名称
CONTAINER_NAME="leadyolo"    # 容器名称
HOST_CODE_PATH="/home/free/Python/LEAD-YOLO"
HOST_DATA_PATH="/home/free/dataset"
# ===========================================

# 1. 自动检测宿主机当前用户的 UID 和 GID
USER_ID=$(id -u)
GROUP_ID=$(id -g)

echo "检测到宿主机用户 - UID: $USER_ID, GID: $GROUP_ID"

# 2. 权限预修复：收回之前 root 创建文件夹的控制权
# 这步需要 sudo，它会把挂载目录下的所有文件所有者改回为你自己
echo "正在同步宿主机目录权限，请稍候..."
sudo chown -R $USER_ID:$GROUP_ID "$HOST_CODE_PATH"
sudo chown -R $USER_ID:$GROUP_ID "$HOST_DATA_PATH"

# 3. 检查并删除同名旧容器（防止冲突）
if [ "$(docker ps -aq -f name=$CONTAINER_NAME)" ]; then
    echo "发现旧容器 $CONTAINER_NAME，正在删除..."
    docker rm -f $CONTAINER_NAME
fi

# 4. 启动容器
echo "正在启动容器: $CONTAINER_NAME ..."

docker run -it \
    --name "$CONTAINER_NAME" \
    --gpus all \
    -u "$USER_ID:$GROUP_ID" \
    --shm-size=8g \
    --ipc=host \
    --security-opt seccomp=unconfined \
    -v "$HOST_DATA_PATH":/workspace/dataset \
    -v "$HOST_CODE_PATH":/workspace/LEAD-YOLO \
    -e PROJ_LIB=/opt/conda/share/proj \
    -w /workspace/LEAD-YOLO \
    "$IMAGE_NAME" \
    /bin/bash