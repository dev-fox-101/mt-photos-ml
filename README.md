# MT Photos 智能识别+人脸识别API

基于 immich-machine-learning:v3.4.1 镜像构建，为MT Photos 提供CLIP识别、文本识别、人脸识别的API；

修改了原始镜像中main.py部分代码，重新打包镜像覆盖/usr/src/immich_ml/main.py文件；


- CLIP识别模型使用 `XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k`
  - 这个模型相较于官方镜像中的 cn-clip 模型，解决了不认识颜色的问题
- OCR识别模型使用 `PP-OCRv5_mobile`
  - 与官方镜像效果差不多 
- 人脸识别模型使用 `buffalo_l`
  - 与官方镜像效果一样


镜像原始代码地址：

https://github.com/immich-app/immich/tree/v3.4.1/machine-learning

---
本项目GitHub代码仓库地址：

https://github.com/dev-fox-101/mt-photos-ml


使用教程：

https://mtmt.tech/docs/advanced/ml/


## docker镜像说明

DockerHub镜像仓库地址：
https://hub.docker.com/r/devfox101/mt-photos-ml

镜像Tags说明：

- `devfox101/mt-photos-ml:v3.4.1`：支持 `linux/amd64` 和 `linux/arm64` 多架构 CPU 处理识别任务，Intel、AMD、ARM 架构 NAS 以及 M 系列芯片 Mac 均可直接运行
- `devfox101/mt-photos-ml:v3.4.1-arm`：`linux/arm64` 架构的 CPU 镜像（保留以兼容旧配置）
- `devfox101/mt-photos-ml:v3.4.1-cuda`：Nvidia显卡使用GPU处理识别任务，需要Nvidia显卡
- `devfox101/mt-photos-ml:v3.4.1-openvino`：Intel CPU使用OpenVINO调用核显或者独立显卡处理识别任务
- `devfox101/mt-photos-ml:v3.4.1-rocm`：AMD显卡使用GPU处理识别任务，需要AMD显卡
- `devfox101/mt-photos-ml:v3.4.1-rknn`：Rockchip使用GPU处理识别任务，支持RK3566, RK3568, RK3576 and RK3588
- `devfox101/mt-photos-ml:v3.4.1-armnn`：ARM Mali GPU使用GPU处理识别任务

详细的硬件加速配置，请查看：
https://docs.immich.app/features/ml-hardware-acceleration/

## 本地构建与运行

### docker build

```bash
# 构建当前架构 CPU 镜像（默认使用 Dockerfile 中的 IMMICH_VERSION=v3.4.1）
docker build -t mt-photos-ml:v3.4.1 .

# 指定基础镜像版本构建
docker build --build-arg IMMICH_VERSION=v3.4.1 -t mt-photos-ml:v3.4.1 .

# 构建其他硬件加速或架构变体镜像（任选对应的 Dockerfile）
docker build -f arm.Dockerfile -t mt-photos-ml:v3.4.1-arm .
docker build -f cuda.Dockerfile -t mt-photos-ml:v3.4.1-cuda .
docker build -f openvino.Dockerfile -t mt-photos-ml:v3.4.1-openvino .
docker build -f rocm.Dockerfile -t mt-photos-ml:v3.4.1-rocm .
docker build -f rknn.Dockerfile -t mt-photos-ml:v3.4.1-rknn .
docker build -f armnn.Dockerfile -t mt-photos-ml:v3.4.1-armnn .
```

### docker run

```bash
# 运行本地构建的 CPU 镜像
docker run -d \
  --name mt-photos-ml \
  --restart unless-stopped \
  -p 8060:3003 \
  -e API_AUTH_KEY=mt_photos_ai_extra \
  -v /mnt/mt-photos/ml-cache:/cache \
  mt-photos-ml:v3.4.1

# 运行本地构建的 CUDA 镜像
docker run -d \
  --name mt-photos-ml \
  --restart unless-stopped \
  --gpus all \
  -p 8060:3003 \
  -e API_AUTH_KEY=mt_photos_ai_extra \
  -v /mnt/mt-photos/ml-cache:/cache \
  mt-photos-ml:v3.4.1-cuda

# 运行本地构建的 OpenVINO 镜像
docker run -d \
  --name mt-photos-ml \
  --restart unless-stopped \
  --device /dev/dri:/dev/dri \
  -p 8060:3003 \
  -e API_AUTH_KEY=mt_photos_ai_extra \
  -v /mnt/mt-photos/ml-cache:/cache \
  mt-photos-ml:v3.4.1-openvino
```

启动后可访问 `http://127.0.0.1:8060/ping`（返回 `pong`）或 `http://127.0.0.1:8060/` 验证服务状态。

## GitHub Actions 构建与推送

项目已配置两步式手动发布工作流，支持在 GitHub 后台输入 `immich-machine-learning` 版本号并按变体并行构建，推送至 **Docker Hub**（默认 `devfox101/mt-photos-ml`）与 **阿里云镜像仓库**（默认 `registry.cn-hangzhou.aliyuncs.com/mtphotos/mt-photos-ml`）：

1. **构建并推送版本镜像**（[`.github/workflows/docker-publish.yml`](.github/workflows/docker-publish.yml)）
   - **触发时机**：在 GitHub 仓库 **Actions -> Build and Push Docker Image -> Run workflow** 手动触发：
     - `immich_version`（可选）：指定上游基础镜像版本（如 `v3.4.1`），留空则自动读取 `Dockerfile` 中的 `IMMICH_VERSION`。
     - `variants`（默认 `all`）：要构建的变体，支持 `all` 或逗号分隔（`cpu,arm,cuda,openvino,rocm,rknn,armnn`）。
     - `push_dockerhub` / `push_aliyun`：勾选推送目标仓库；两者均取消勾选则仅做构建测试不推送。
   - **发布标签**：自动推送对应版本标签 `<仓库>:<IMMICH_VERSION>`（含 `linux/amd64,linux/arm64` 多架构）及各变体后缀标签（**默认不推送 `latest`**）。
2. **手动升级 `latest` 标签**（[`.github/workflows/promote-latest.yml`](.github/workflows/promote-latest.yml)）
   - 验证版本镜像无误后，在 GitHub 仓库 **Actions -> Promote to Latest -> Run workflow** 手动触发（`version` 留空默认读取 `Dockerfile` 中的 `IMMICH_VERSION`，支持 `variants`、`promote_dockerhub`、`promote_aliyun` 选择）。
   - 通过 `docker buildx imagetools create` 直接将已发布的版本清单升级为 `latest` / `<variant>-latest`（如 `arm-latest`、`cuda-latest`、`openvino-latest`、`rocm-latest`、`rknn-latest`、`armnn-latest`），无需重新构建。

- **前置配置**：在 GitHub 仓库 `Settings -> Secrets and variables -> Actions` 中配置：
  - **Secrets**：
    - `DOCKERHUB_USERNAME`：Docker Hub 用户名
    - `DOCKERHUB_TOKEN`：Docker Hub Access Token（需具备 Read & Write 权限）
    - `ALIYUN_REGISTRY_USERNAME`：阿里云容器镜像服务登录用户名
    - `ALIYUN_REGISTRY_PASSWORD`：阿里云容器镜像服务登录密码（固定密码或访问凭证）
  - **Variables（可选）**：
    - `DOCKERHUB_REPO`：自定义 Docker Hub 推送目标仓库名（默认 `devfox101/mt-photos-ml`）
    - `ALIYUN_REGISTRY_REPO`：自定义阿里云推送目标仓库地址（默认 `registry.cn-hangzhou.aliyuncs.com/mtphotos/mt-photos-ml`）

## 支持配置的环境变量

- **API_AUTH_KEY**：API认证密钥，用于保护API接口，防止被恶意访问， 默认值为： `mt_photos_ai_extra`
- **OCR_MODEL_NAME**：OCR模型名称，用于指定使用哪个OCR模型进行文字识别，默认值为： `PP-OCRv5_mobile`
- **CLIP_VISUAL_MODEL_NAME**：CLIP模型名称，用于指定使用哪个CLIP模型进行图片识别，默认值为： `XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k`
- **CLIP_TEXTUAL_MODEL_NAME**：CLIP模型名称，用于指定使用哪个CLIP模型进行文本处理，默认值为： `XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k`
- **FACE_DETECTION_MODEL_NAME**：人脸检测模型名称，用于指定使用哪个模型进行人脸检测，默认值为： `buffalo_l`
- **FACE_RECOGNITION_MODEL_NAME**：人脸特征提取模型名称，用于指定使用哪个模型进行人脸特征提取，默认值为： `buffalo_l`
- **FACE_MIN_SCORE**：人脸检测最小置信度，默认值为： `0.65`


### CLIP模型选择

`XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k` 和 `XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k`
对于中文特有的一些元素搜索效果相较与nllb模型更好，比如：春节、鞭炮之类; 因此使用了XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k 作为默认值；

查看支持的CLIP模型：https://docs.immich.app/features/searching/#clip-models

#### 容器环境变量中配置CLIP模型

在创建容器时，增加这2个环境变量： `-e CLIP_VISUAL_MODEL_NAME=XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k -e CLIP_TEXTUAL_MODEL_NAME=XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k` 

可以指定CLIP模型使用XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k


#### CLIP模型返回的向量长度

默认CLIP模型返回的向量长度为512，比如使用的模型返回的向量长度不是512，需要在 智能识别API配置那边通过 自定义CLIP向量长度 来修改；

比如以下CLIP模型返回的向量长度不是512：

- 'XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k': { dimSize: 1024 }
- 'nllb-clip-base-siglip__mrl': { dimSize: 768 }
- 'nllb-clip-base-siglip__v1': { dimSize: 768 }
- 'nllb-clip-large-siglip__mrl': { dimSize: 1152 }
- 'nllb-clip-large-siglip__v1': { dimSize: 1152 }


## 下载镜像、创建docker容器

注意：需要有目录映射 /cache，它是用于存储各种识别模型的文件

x86 CPU：
```bash
docker pull devfox101/mt-photos-ml:v3.4.1

docker run -i -p 8060:3003 -e API_AUTH_KEY=mt_photos_ai_extra -v /mnt/mt-photos/ml-cache:/cache --name mt-photos-ml --restart="unless-stopped" devfox101/mt-photos-ml:v3.4.1
```

arm64 CPU：
```bash
docker pull devfox101/mt-photos-ml:v3.4.1-arm

docker run -i -p 8060:3003 -e API_AUTH_KEY=mt_photos_ai_extra -v /mnt/mt-photos/ml-cache:/cache --name mt-photos-ml --restart="unless-stopped" devfox101/mt-photos-ml:v3.4.1-arm
```


cuda加速 ：
```bash
docker pull devfox101/mt-photos-ml:v3.4.1-cuda

docker run --gpus all -i -p 8060:3003 -e API_AUTH_KEY=mt_photos_ai_extra -v /mnt/mt-photos/ml-cache:/cache --name mt-photos-ml --restart="unless-stopped" devfox101/mt-photos-ml:v3.4.1-cuda
```

openvino加速 ：
```bash
docker pull devfox101/mt-photos-ml:v3.4.1-openvino

docker run -i -p 8060:3003 -e API_AUTH_KEY=mt_photos_ai_extra --device /dev/dri:/dev/dri -v /mnt/mt-photos/ml-cache:/cache --name mt-photos-ml --restart="unless-stopped" devfox101/mt-photos-ml:v3.4.1-openvino
```


> 无法下载镜像的解决方法：https://mtmt.tech/docs/advanced/network

### yaml模板

完整的yaml模板：

```yaml
version: "3"

services:
  mtphotos:
    image: registry.cn-hangzhou.aliyuncs.com/mtphotos/mt-photos:latest
    container_name: mtphotos
    restart: always
    ports:
      - 8063:8063
    volumes:
      - /volume1/docker/mt_photos/config:/config
      - /volume1/photos/mt_photos_upload:/upload
      - /volume1/xxx/其他需要映射的目录:/photos #提示：下面这2行是其他需要映射给容器的文件夹，如果没有可以删除这2行
      - /volume1/xxx/xxx/share_photos:/share_photos #提示：目录映射必须要用 : 分隔开，左边填写nas中的文件路径， 右边添加映射到容器内的路径， 也就是添加图库时选择的文件夹路径
      #- /etc/localtime:/etc/localtime:ro  # 如果服务器时区不是UTC+8，需要添加这行来覆盖镜像内部的时区
    environment:
      - TZ=Asia/Shanghai # 指定容器内的时区
      - LANG=C.UTF-8
    depends_on:
      - mtphotos_ai
# =======================     
# 以上部分不需要修改，保持原来的配置不变
# 修改下面这部分：   
# =======================     
  mtphotos_ai: 
    image: devfox101/mt-photos-ml:v3.4.1  # tag v3.4.1可以根据运行的环境替换为 v3.4.1-arm 、 v3.4.1-cuda 、 v3.4.1-openvino
#    runtime: nvidia  # 如果需要使用cuda，就取消这一行的注释
    container_name: mtphotos_ai
    restart: always
#    devices:
#      - "/dev/dri:/dev/dri" #如果需要使用intel核显，就取消这一行和上一行的注释
    ports:
      - 8060:3003
    volumes:
      - /volume1/docker/mt_photos/ml-cache:/cache #用来存放各种识别模型的文件
    environment:
      - API_AUTH_KEY=mt_photos_ai_extra
      - CLIP_VISUAL_MODEL_NAME=XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k
      - CLIP_TEXTUAL_MODEL_NAME=XLM-Roberta-Large-ViT-H-14__frozen_laion5b_s13b_b90k
```


---

## 添加api使用

返回MT Photos的系统设置中，在智能识别API 和 人脸识别API配置中；

**接口地址** 填写 **http://[nas的IP]:8060**

**API_AUTH_KEY** 填写 **mt_photos_ai_extra**

---

### 提前下载模型文件
**提示：** 第一次调用api时，容器内会下载模型到容器内的 /cache 文件夹内，因此根据网络环境，需要等待一段时间才能识别；


可以提前下载这个zip文件，然后解压到/volume1/docker/mt_photos/ml-cache（也就是映射/cache的那个文件夹）内；注意最终 ml-cache 文件夹内有 clip、facial-recognition、ocr 这3个文件夹，注意解压文件后目录不要放错；

https://github.com/dev-fox-101/mt-photos-ml/releases/download/v2.5.6/ml-cache.zip

以/volume1/docker/mt_photos/ml-cache 文件夹，内部文件层级举例：
```txt
.
└── ml-cache
    ├── clip
    │   └── XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k
    │       ├── README.md
    │       ├── config.json
    │       ├── models--immich-app--XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k
    │       │   └── refs
    │       │       └── main
    │       ├── textual
    │       │   ├── model.onnx
    │       │   ├── sentencepiece.bpe.model
    │       │   ├── special_tokens_map.json
    │       │   ├── tokenizer.json
    │       │   └── tokenizer_config.json
    │       └── visual
    │           ├── model.onnx
    │           └── preprocess_cfg.json
    ├── facial-recognition
    │   └── buffalo_l
    │       ├── README.md
    │       ├── detection
    │       │   ├── model.onnx
    │       │   └── rknpu
    │       │       ├── rk3566
    │       │       │   └── model.rknn
    │       │       ├── rk3568
    │       │       │   └── model.rknn
    │       │       ├── rk3576
    │       │       │   └── model.rknn
    │       │       └── rk3588
    │       │           └── model.rknn
    │       ├── models--immich-app--buffalo_l
    │       │   └── refs
    │       │       └── main
    │       └── recognition
    │           ├── model.onnx
    │           └── rknpu
    │               ├── rk3566
    │               │   └── model.rknn
    │               ├── rk3568
    │               │   └── model.rknn
    │               ├── rk3576
    │               │   └── model.rknn
    │               └── rk3588
    │                   └── model.rknn
    └── ocr
        └── PP-OCRv5_mobile
            ├── detection
            │   └── model.onnx
            └── recognition
                └── model.onnx

27 directories, 24 files
```

---


### 清除旧数据+重新识别

--- 

#### CLIP

如果之前已经使用`mtphotos/mt-photos-ai`处理了 **CLIP识别**；

由于模型的变化，需要清除旧数据后重新识别，操作步骤为： 

- 1、关闭CLIP识别，并且确认当前没有在执行的后台任务
- 2、在系统维护工具中，执行 **【CLIP识别】- 清空识别结果，然后重新识别所有照片** 任务
- 3、等待后台任务中 **重置CLIP识别状态中** 任务完成后，再开启CLIP识别
- 4、等待 CLIP识别识别完成

--- 

#### 文本识别 

文本识别 **不需要**清空旧数据+重新识别；

--- 

#### 人脸识别 

如果之前使用的是 `devfox101/mt-photos-insightface-unofficial` 或者 `devfox101/mt-photos-ai` 镜像，并且人脸识别模型是默认的 buffalo_l 模型，那么**不需要**清空旧数据+重新识别；

如果之前使用的不是insightface相关的镜像， 可以按这个步骤清空数据重新识别：

- 1、先关闭人脸识别开关，确认没有正在运行的人脸识别任务；

- 2、在工具=>系统维护工具 中执行 【人物相册】- 重建全部数据。建议在清空识别结果前，对数据库进行一次备份；

- 3、等待后台任务中数据清除任务完成之后，再切换内置识别模型或人脸识别API

- 4、填写API配置，注意：当换了人脸识别的API后，请检查人脸置信度和匹配差异值阈值是否为安装教程中推荐的值

- 5、最后打开人脸识别开关，查看后台任务信息


