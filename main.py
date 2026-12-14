import asyncio
import gc
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import partial
from io import BytesIO
from typing import Any, AsyncGenerator, Callable
from zipfile import BadZipFile

import cv2
import numpy as np
import orjson
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from onnxruntime.capi.onnxruntime_pybind11_state import InvalidProtobuf, NoSuchFile
from PIL import Image
from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.formparsers import MultiPartParser

from immich_ml import allocator
from immich_ml.models.base import InferenceEntry, InferenceModel
from immich_ml.models.transforms import decode_pil
from immich_ml.sessions.ort import flush_denormals

from .config import PreloadModelData, log, settings
from .models.cache import ModelCache
from .pipeline import Clip, FacialRecognition, Ocr, PipelineRequest, Slot
from .schemas import (
    FaceDetectionOptions,
    FaceRecognitionOptions,
    InferenceResponse,
    ModelFormat,
    ModelIdentity,
    ModelTask,
    Options,
    TextDetectionOptions,
    TextRecognitionOptions,
    TextualOptions,
    VisualOptions,
)

# API 认证密钥
api_auth_key = os.getenv("API_AUTH_KEY", "mt_photos_ai_extra")

# 模型名称配置
ocr_model_name = os.getenv("OCR_MODEL_NAME", "PP-OCRv5_mobile")
clip_visual_model_name = os.getenv("CLIP_VISUAL_MODEL_NAME", "XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k")
clip_textual_model_name = os.getenv("CLIP_TEXTUAL_MODEL_NAME", "XLM-Roberta-Base-ViT-B-32__laion5b_s13b_b90k")
face_detection_model_name = os.getenv("FACE_DETECTION_MODEL_NAME", "buffalo_l")
face_recognition_model_name = os.getenv("FACE_RECOGNITION_MODEL_NAME", "buffalo_l")
face_min_score = float(os.getenv("FACE_MIN_SCORE", "0.65"))


class ORJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return orjson.dumps(content, option=orjson.OPT_SERIALIZE_NUMPY)


class ClipTxtRequest(BaseModel):
    text: str


PIPELINE_REQUEST = TypeAdapter(PipelineRequest)
MultiPartParser.spool_max_size = 2**26  # spools to disk if payload is 64 MiB or larger

model_cache = ModelCache()
thread_pool: ThreadPoolExecutor | None = None
MODEL_FILE_ERRORS = (InvalidProtobuf, NoSuchFile)
active_requests = 0
last_called: float | None = None
release: asyncio.TimerHandle | None = None


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    global thread_pool
    log.info(
        (
            "Created in-memory cache with unloading "
            f"{f'after {settings.model_ttl}s of inactivity' if settings.model_ttl > 0 else 'disabled'}."
        )
    )

    try:
        flush_denormals()  # for work that runs on the event loop's own thread
        if settings.request_threads > 0:
            # asyncio is a huge bottleneck for performance, so we use a thread pool to run blocking code
            thread_pool = ThreadPoolExecutor(settings.request_threads, initializer=flush_denormals)
            log.info(f"Initialized request thread pool with {settings.request_threads} threads.")
        if settings.model_ttl > 0 and settings.model_ttl_poll_s > 0:
            asyncio.ensure_future(idle_shutdown_task())
        if settings.preload is not None:
            await preload_models(settings.preload)
            allocator.release()
        yield
    finally:
        log.handlers.clear()
        model_cache.clear()
        if thread_pool is not None:
            thread_pool.shutdown()
        gc.collect()


async def preload_models(preload: PreloadModelData) -> None:
    requests = [
        *(PipelineRequest(clip=Clip(textual=Slot(name, TextualOptions()))) for name in _names(preload.clip.textual)),
        *(PipelineRequest(clip=Clip(visual=Slot(name, VisualOptions()))) for name in _names(preload.clip.visual)),
        *(
            PipelineRequest(facial_recognition=FacialRecognition(detection=Slot(name, FaceDetectionOptions())))
            for name in _names(preload.facial_recognition.detection)
        ),
        *(
            PipelineRequest(facial_recognition=FacialRecognition(recognition=Slot(name, FaceRecognitionOptions())))
            for name in _names(preload.facial_recognition.recognition)
        ),
        *(
            PipelineRequest(
                ocr=Ocr(detection=Slot(name, TextDetectionOptions(max_resolution=preload.ocr.max_resolution)))
            )
            for name in _names(preload.ocr.detection)
        ),
        *(
            PipelineRequest(ocr=Ocr(recognition=Slot(name, TextRecognitionOptions())))
            for name in _names(preload.ocr.recognition)
        ),
    ]
    for entry in (entry for request in requests for entry in request.entries()):
        await _preload(entry)


async def _preload[O: Options](entry: InferenceEntry[O]) -> None:
    log.info(f"Preloading: {entry}")
    model = await load(model_cache.get(entry))
    await attempt(model, model.build, MODEL_FILE_ERRORS)


def _names(setting: str | None) -> list[str]:
    return [] if setting is None else [name.strip() for name in setting.split(",")]


async def update_state() -> AsyncGenerator[None, None]:
    global active_requests, last_called, release
    active_requests += 1
    last_called = time.time()
    if release is not None:
        release.cancel()
        release = None
    try:
        yield
    finally:
        active_requests -= 1
        if not active_requests:
            release = asyncio.get_running_loop().call_later(5, allocator.release)


def get_entries(entries: str = Form()) -> list[InferenceEntry[Any]]:
    try:
        found = list(PIPELINE_REQUEST.validate_json(entries).entries())
    except (ValidationError, ValueError) as e:
        log.error(f"Invalid request format: {e}")
        raise HTTPException(422, "Invalid request format.")
    if not found:
        raise HTTPException(422, "No model task requested.")
    return found


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
def ping() -> PlainTextResponse:
    return PlainTextResponse("pong")


async def verify_header(api_key: str = Header(...)) -> str:
    """验证 API 密钥"""
    if api_key != api_auth_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


@app.get("/", response_class=HTMLResponse)
async def top_info() -> str:
    """服务首页信息"""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>MT Photos AI Server</title>
    <style>p{text-align: center;}</style>
</head>
<body>
<p style="font-weight: 600;">MT Photos智能识别服务</p>
<p>服务状态： 运行中</p>
<p>使用方法： <a href="https://mtmt.tech/docs/advanced/ocr_api">https://mtmt.tech/docs/advanced/ocr_api</a></p>
</body>
</html>"""
    return html_content


@app.post("/check")
async def check_req(api_key: str = Depends(verify_header)) -> dict[str, Any]:
    """检查服务状态"""
    return {
        "result": "pass",
        "title": "mt-photos-ai服务",
        "help": "https://mtmt.tech/docs/advanced/ocr_api",
        "detector_backend": "insightface",
        "recognition_model": face_recognition_model_name,
        "facial_min_score": face_min_score,
        "facial_max_distance": 0.5,
        "env_use_dml": False,
    }


@app.post("/restart")
async def restart(api_key: str = Depends(verify_header)) -> dict[str, str]:
    """重启服务接口（预留）"""
    return {"result": "pass"}


@app.post("/restart_v2")
async def restart_v2(api_key: str = Depends(verify_header)) -> dict[str, str]:
    """重启服务接口 V2（预留）"""
    return {"result": "pass"}


def to_fixed(num: float) -> str:
    """将数字格式化为保留2位小数的字符串"""
    return str(round(num, 2))


def trans_ocr_result(result: Any) -> dict[str, Any]:
    """转换 OCR 结果格式以兼容 server.py"""
    texts = []
    scores = []
    boxes = []
    if result is None:
        return {"texts": texts, "scores": scores, "boxes": boxes}
    for res_i in result:
        dt_box = res_i[0]
        box = {
            "x": to_fixed(dt_box[0][0]),
            "y": to_fixed(dt_box[0][1]),
            "width": to_fixed(dt_box[1][0] - dt_box[0][0]),
            "height": to_fixed(dt_box[2][1] - dt_box[0][1]),
        }
        boxes.append(box)
        texts.append(res_i[1])
        scores.append(f"{res_i[2]:.2f}")
    return {"texts": texts, "scores": scores, "boxes": boxes}


@app.post("/ocr", dependencies=[Depends(update_state)])
async def ocr_endpoint(
    file: bytes = File(..., description="Image file"),
    api_key: str = Depends(verify_header),
) -> dict[str, Any]:
    """OCR 文字识别接口"""
    image_bytes = file
    try:
        # 检查图片尺寸
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"result": [], "msg": "Invalid image format"}
        height, width, _ = img.shape
        if width > 10000 or height > 10000:
            return {"result": [], "msg": "height or width out of range"}

        # 使用 predict 逻辑进行 OCR
        pil_img = await run(lambda: decode_pil(image_bytes))

        # 构建 OCR pipeline 请求
        ocr_request = PipelineRequest(
            ocr=Ocr(
                detection=Slot(ocr_model_name, TextDetectionOptions()),
                recognition=Slot(ocr_model_name, TextRecognitionOptions()),
            )
        )

        entries = list(ocr_request.entries())
        response = await run_inference(pil_img, entries)

        # 转换结果为 server.py 格式
        if ModelTask.OCR.value in response:
            ocr_output = response[ModelTask.OCR.value]
            if isinstance(ocr_output, dict):
                result_list = []
                texts = ocr_output.get("text", [])
                text_scores = ocr_output.get("textScore", np.array([]))
                boxes = ocr_output.get("box", np.array([]))

                # 将扁平化的 box 数组重塑为 4x2 格式
                if len(boxes) > 0:
                    boxes_reshaped = boxes.reshape(-1, 4, 2)
                    for i, text in enumerate(texts):
                        if i < len(boxes_reshaped):
                            box = boxes_reshaped[i]
                            score = float(text_scores[i]) if i < len(text_scores) else 0.0
                            # 转换为 [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] 格式
                            box_formatted = [[float(box[j][0] * width), float(box[j][1] * height)] for j in range(4)]
                            result_list.append([box_formatted, text, score])

                # 按 Y 坐标排序（从上到下）
                result_list.sort(key=lambda x: x[0][0][1])
                formatted_result = trans_ocr_result(result_list)
                return {"result": formatted_result}

        return {"result": {"texts": [], "scores": [], "boxes": []}}
    except Exception as e:
        log.error(f"OCR error: {e}")
        return {"result": [], "msg": str(e)}


@app.post("/clip/img", dependencies=[Depends(update_state)])
async def clip_process_image(
    file: bytes = File(..., description="Image file"),
    api_key: str = Depends(verify_header),
) -> dict[str, Any]:
    """CLIP 图像编码接口"""
    image_bytes = file
    try:
        # 检查图片尺寸
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return {"result": [], "msg": "Invalid image format"}

        # 解码 PIL 图像
        pil_img = await run(lambda: decode_pil(image_bytes))

        # 构建 CLIP visual pipeline 请求
        clip_request = PipelineRequest(
            clip=Clip(visual=Slot(clip_visual_model_name, VisualOptions()))
        )

        entries = list(clip_request.entries())
        response = await run_inference(pil_img, entries)

        # 解析 embedding 结果
        if ModelTask.SEARCH.value in response:
            embedding_str = response[ModelTask.SEARCH.value]
            if isinstance(embedding_str, str):
                embedding = orjson.loads(embedding_str)
                # 格式化为 server.py 的返回格式
                return {"result": ["{:.16f}".format(vec) for vec in embedding]}

        return {"result": []}
    except Exception as e:
        log.error(f"CLIP image error: {e}")
        return {"result": [], "msg": str(e)}


@app.post("/clip/txt", dependencies=[Depends(update_state)])
async def clip_process_txt(
    request: ClipTxtRequest,
    api_key: str = Depends(verify_header),
) -> dict[str, Any]:
    """CLIP 文本编码接口"""
    try:
        text = request.text

        # 构建 CLIP textual pipeline 请求
        clip_request = PipelineRequest(
            clip=Clip(textual=Slot(clip_textual_model_name, TextualOptions()))
        )

        entries = list(clip_request.entries())
        response = await run_inference(text, entries)

        # 解析 embedding 结果
        if ModelTask.SEARCH.value in response:
            embedding_str = response[ModelTask.SEARCH.value]
            if isinstance(embedding_str, str):
                embedding = orjson.loads(embedding_str)
                # 格式化为 server.py 的返回格式
                return {"result": ["{:.16f}".format(vec) for vec in embedding]}

        return {"result": []}
    except Exception as e:
        log.error(f"CLIP text error: {e}")
        return {"result": [], "msg": str(e)}


@app.post("/represent", dependencies=[Depends(update_state)])
async def represent_endpoint(
    file: bytes = File(..., description="Image file"),
    content_type: str = Header(default="image/jpeg", alias="content-type"),
    api_key: str = Depends(verify_header),
) -> dict[str, Any]:
    """人脸识别接口"""
    image_bytes = file
    try:
        img = None
        # 处理 GIF 文件
        if content_type == "image/gif":
            with Image.open(BytesIO(image_bytes)) as pil_img:
                if pil_img.is_animated:
                    pil_img.seek(0)
                frame = pil_img.convert("RGB")
                np_arr = np.array(frame)
                img = cv2.cvtColor(np_arr, cv2.COLOR_RGB2BGR)

        if img is None:
            # 使用 OpenCV 解码其他图片类型
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            err = "The uploaded file is not a valid image format or is corrupted."
            return {"result": [], "msg": str(err)}

        height, width, _ = img.shape
        if width > 10000 or height > 10000:
            return {"result": [], "msg": "height or width out of range"}

        data: dict[str, Any] = {
            "detector_backend": "insightface",
            "recognition_model": face_recognition_model_name,
        }

        # 构建人脸识别 pipeline 请求
        face_request = PipelineRequest(
            facial_recognition=FacialRecognition(
                detection=Slot(face_detection_model_name, FaceDetectionOptions(min_score=face_min_score)),
                recognition=Slot(face_recognition_model_name, FaceRecognitionOptions()),
            )
        )

        entries = list(face_request.entries())

        # 将 OpenCV 图像转换为 PIL 用于推理
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        response = await run_inference(pil_img, entries)

        # 转换结果格式
        if ModelTask.FACIAL_RECOGNITION.value in response:
            faces = response[ModelTask.FACIAL_RECOGNITION.value]
            if isinstance(faces, list):
                embedding_objs = []
                for face in faces:
                    embedding_str = face.get("embedding", "[]")
                    embedding = orjson.loads(embedding_str)
                    bbox = face.get("boundingBox", {})
                    score = face.get("score", 0.0)

                    x1, y1 = bbox.get("x1", 0), bbox.get("y1", 0)
                    x2, y2 = bbox.get("x2", 0), bbox.get("y2", 0)
                    resp_obj = {
                        "embedding": embedding,
                        "facial_area": {
                            "x": int(x1),
                            "y": int(y1),
                            "w": int(x2 - x1),
                            "h": int(y2 - y1),
                        },
                        "face_confidence": float(score),
                    }
                    embedding_objs.append(resp_obj)

                data["result"] = embedding_objs
                return data

        data["result"] = []
        return data
    except Exception as e:
        if "set enforce_detection" in str(e):
            return {"result": []}
        log.error(f"Face recognition error: {e}")
        return {"result": [], "msg": str(e)}


@app.post("/predict", dependencies=[Depends(update_state)])
async def predict(
    entries: list[InferenceEntry[Any]] = Depends(get_entries),
    image: bytes | None = File(default=None),
    text: str | None = Form(default=None),
) -> Any:
    if image is not None:
        decoded = await run(lambda: decode_pil(image))
        if decoded.width == 0 or decoded.height == 0:
            raise HTTPException(400, "Image has zero width or height")
        inputs: Image.Image | str = decoded
    elif text is not None:
        inputs = text
    else:
        raise HTTPException(400, "Either image or text must be provided")
    response = await run_inference(inputs, entries)
    return ORJSONResponse(response)


async def run_inference(payload: Image.Image | str, entries: list[InferenceEntry[Any]]) -> InferenceResponse:
    read: set[ModelIdentity] = set()

    async def _run_inference[O: Options](entry: InferenceEntry[O]) -> Any:
        model = model_cache.get(entry, ttl=settings.model_ttl)
        read.update(model.depends)
        if missing := [dep for dep in model.depends if dep not in runs]:
            raise HTTPException(400, f"{entry.model.__name__} depends on output of {missing[0]}")
        inputs = [payload, *[await runs[dep] for dep in model.depends]]
        model = await load(model)
        return await attempt(model, partial(model.predict, *inputs, options=entry.options), MODEL_FILE_ERRORS)

    runs = {entry.model.identity: asyncio.create_task(_run_inference(entry)) for entry in entries}
    outputs = await asyncio.gather(*runs.values(), return_exceptions=True)
    for output in outputs:
        if isinstance(output, BaseException):
            raise output
    response: InferenceResponse = {  # a task answers with the output no other model of it reads
        entry.model.identity[1].value: output
        for entry, output in zip(entries, outputs)
        if entry.model.identity not in read
    }
    if isinstance(payload, Image.Image):
        response["imageHeight"], response["imageWidth"] = payload.height, payload.width

    return response


async def run[R](func: Callable[[], R]) -> R:
    if thread_pool is None:
        return func()
    return await asyncio.get_running_loop().run_in_executor(thread_pool, func)


async def load[O: Options](model: InferenceModel[O]) -> InferenceModel[O]:
    if not model.loaded:
        await attempt(model, model.load, (OSError, BadZipFile, *MODEL_FILE_ERRORS))
    return model


async def attempt[O: Options, R](
    model: InferenceModel[O], func: Callable[[], R], corrupt: tuple[type[Exception], ...]
) -> R:
    def _attempt() -> R:
        if not model.loaded and model.load_attempts > 1:
            raise HTTPException(500, f"Failed to load model '{model.model_name}'")
        try:
            return func()
        except FileNotFoundError as e:
            if model.model_format == ModelFormat.ONNX:
                raise e
            log.warning(
                f"{model.model_format.upper()} is available, but model '{model.model_name}' does not support it.",
                exc_info=e,
            )
            model.unload()
            model.model_format = ModelFormat.ONNX
            return func()

    try:
        return await run(_attempt)
    except corrupt as e:
        log.warning(
            f"Failed to load {model.model_type.replace('_', ' ')} model '{model.model_name}', clearing cache: {e}"
        )
        model.unload()
        model.clear_cache()
        return await run(_attempt)


async def idle_shutdown_task() -> None:
    while True:
        if last_called is not None and not active_requests and time.time() - last_called > settings.model_ttl:
            log.info("Shutting down due to inactivity.")
            os.kill(os.getpid(), signal.SIGINT)
            break
        await asyncio.sleep(settings.model_ttl_poll_s)
