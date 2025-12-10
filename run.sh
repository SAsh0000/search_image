#!/bin/bash

# PU-Net PyTorch Docker環境の実行スクリプト
# 指定されたdocker runコマンドを実行します

set -e

DOCKER_IMAGE_NAME="clip"
DOCKER_TAG="latest"
CONTAINER_NAME="clip-container"

WORKSPACE_PATH="/home/ashihara/search_image"
# DATA_PATH="/data/Users/projects/kct/data"

echo "=== Docker環境の実行 ==="
echo "イメージ名: ${DOCKER_IMAGE_NAME}:${DOCKER_TAG}"
echo "コンテナ名: ${CONTAINER_NAME}"
echo "ワークスペース: ${WORKSPACE_PATH} -> /workspace"
echo ""

# Dockerコンテナの実行
echo "Dockerコンテナを実行しています..."
echo ""

# for coding
# docker run \
#     -it \
#     --rm \
#     --gpus all \
#     --name ${CONTAINER_NAME} \
#     -v ${WORKSPACE_PATH}:/workspace \
#     -v ${DATA_PATH}:/data \
#     ${DOCKER_IMAGE_NAME}:${DOCKER_TAG} \
#     bash


# # for training

# docker run -d --rm --gpus all \
#   --name "$CONTAINER_NAME" \
#   -v "$WORKSPACE_PATH":/GL-ONNX \
#   -w /PU-Net_pytorch \
#   "$DOCKER_IMAGE_NAME":"$DOCKER_TAG" \
#   bash -lc './train_punet.sh > logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1'

# for jupyter
docker run -it --rm \
    --gpus all \
    --name "${CONTAINER_NAME}" \
    -p 8888:8888 \
    -v "${WORKSPACE_PATH}:/workspace" \
    "${DOCKER_IMAGE_NAME}:${DOCKER_TAG}" \
    jupyter lab \
        --ip=0.0.0.0 \
        --no-browser \
        --ServerApp.token='' \
        --ServerApp.allow_origin='*' \
        --ServerApp.disable_check_xsrf=True \
        --ServerApp.root_dir=/workspace \
        --allow-root


echo ""
echo "コンテナが終了しました。"
