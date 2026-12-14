ARG IMMICH_VERSION=v3.4.1
FROM ghcr.io/immich-app/immich-machine-learning:${IMMICH_VERSION}-openvino

# 覆盖镜像内部的main.py，添加 /ocr 、/clip/img 、/clip/txt 、/represent 这些接口
COPY ./main.py /usr/src/immich_ml/main.py
EXPOSE 3003
