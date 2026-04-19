from ultralytics import YOLO
import cv2
import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import uuid

app = FastAPI(title="儿童危险行为检测接口")

# ====================== 加载模型（只加载一次） ======================
print("⏳ 加载模型中...")
custom_model = YOLO("best.pt")
general_model = YOLO("yolo11n.pt")
pose_model = YOLO("yolo11n-pose.pt")
print("✅ 模型加载完成！")

# 配置
CUSTOM_CLASSES = ["哭泣", "爬楼梯", "套筒", "爬窗户"]
DANGER_CLASSES = {43: "刀具", 76: "剪刀"}
CUSTOM_CONF = 0.5
KNIFE_CONF = 0.1

# ====================== 摔倒判断 ======================
def is_falling_by_pose(keypoints):
    if len(keypoints) < 17:
        return False
    nose = keypoints[0]
    l_ankle = keypoints[15]
    r_ankle = keypoints[16]
    if nose[2] < 0.5 or l_ankle[2] < 0.5 or r_ankle[2] < 0.5:
        return False
    h = abs(max(l_ankle[1], r_ankle[1]) - nose[1])
    w = abs(keypoints[6][0] - keypoints[5][0])
    return h < w * 0.8

def is_falling_by_box(w, h):
    return w > h * 1.3

# ====================== 检测视频 ======================
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    danger = False
    danger_types = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. 自定义行为：套筒/爬窗/哭泣等
        for res in custom_model(frame, conf=CUSTOM_CONF, verbose=False):
            for box in res.boxes:
                cid = int(box.cls)
                if cid < len(CUSTOM_CLASSES):
                    danger = True
                    danger_types.add(CUSTOM_CLASSES[cid])

        # 2. 刀具/剪刀
        for res in general_model(frame, conf=KNIFE_CONF, verbose=False):
            for box in res.boxes:
                cid = int(box.cls)
                if cid in DANGER_CLASSES:
                    danger = True
                    danger_types.add(DANGER_CLASSES[cid])

        # 3. 摔倒
        fall = False
        for res in pose_model(frame, verbose=False):
            if res.keypoints is not None:
                for kp in res.keypoints.data:
                    if is_falling_by_pose(kp):
                        fall = True

        if not fall:
            for res in general_model(frame, verbose=False):
                for box in res.boxes:
                    if int(box.cls) == 0:
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        w = x2 - x1
                        h = y2 - y1
                        if is_falling_by_box(w, h):
                            fall = True
                            break
        if fall:
            danger = True
            danger_types.add("摔倒")

    cap.release()
    return danger, list(danger_types)

# ====================== 接口 ======================
@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    os.makedirs("tmp", exist_ok=True)
    file_path = f"tmp/{uuid.uuid4()}.mp4"

    try:
        with open(file_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        danger, types = detect_video(file_path)

        return {
            "code": 200,
            "danger": danger,
            "warning": "检测到危险行为！！！" if danger else "",
            "danger_types": types
        }
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)