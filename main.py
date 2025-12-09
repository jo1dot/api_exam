from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from ultralytics import YOLO
import numpy as np
import uvicorn
import cv2
import os

app = FastAPI()

model = YOLO("best.pt")

@app.post("/detect/")
async def detect_objects(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
        image_np = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

        orig_h, orig_w = image_np.shape[:2]

        resized_image = cv2.resize(image_np, (640, 640))
        resized_h, resized_w = resized_image.shape[:2]

        results = model.predict(resized_image, verbose=False)[0]

        detections = []
        for box in results.boxes:
            class_id = int(box.cls)
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            x1 = x1 * (orig_w / resized_w)
            x2 = x2 * (orig_w / resized_w)
            y1 = y1 * (orig_h / resized_h)
            y2 = y2 * (orig_h / resized_h)

            detections.append({
                "class": results.names[class_id],
                "confidence": float(box.conf),
                "bbox": [x1, y1, x2, y2]
            })

        return JSONResponse({
            "status": "success",
            "detection_data": {"detections": detections}
        })

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
