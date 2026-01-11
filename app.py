from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import base64
import io
import os

# --- CẤU HÌNH ---
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
app = Flask(__name__)

# --- 1. KHỞI TẠO MODEL ---
print("-" * 50)
print(">>> DANG KHOI TAO HE THONG...")
# tÌM KHUÔN MẶT
prototxt_path = "deploy.prototxt.txt"
weights_path = "res10_300x300_ssd_iter_140000.caffemodel"
face_net = cv2.dnn.readNet(prototxt_path, weights_path)
# NHẬN DIỆN KHẨU TRANG
model_path = 'mask_detector.keras'
mask_model = load_model(model_path)

# LẤY ẢNH KÍCH THƯỚC ĐẦU VÀO 224X224
IMG_WIDTH = mask_model.input_shape[1]
IMG_HEIGHT = mask_model.input_shape[2]

print(f">>> [OK] Da tai model. Input size: ({IMG_WIDTH}, {IMG_HEIGHT})")
print("-" * 50)

# ---  HÀM XỬ LÝ ẢNH ---
def preprocess_face(face_image_rgb):
    try:
        # Resize
        face_resized = cv2.resize(face_image_rgb, (IMG_WIDTH, IMG_HEIGHT))
        # Đổi sang float
        face_array = face_resized.astype("float32")
        # CHIA 255 CHO ĐÚNG KUCS TRAIN
        face_normalized = face_array / 255.0  
        # Expand dims
        face_expanded = np.expand_dims(face_normalized, axis=0)
        return face_expanded
    except Exception as e:
        return None

# ---  ROUTES ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"error": "No image"}), 400

    try:
        #  Giải mã ảnh -> RGB
        header, encoded = data['image'].split(",", 1)
        image_data = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(image_data)) 
        frame_rgb = np.array(image)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    
#tÌM KHUÔN MẶT
    (h, w) = frame_bgr.shape[:2]
    blob = cv2.dnn.blobFromImage(frame_bgr, 1.0, (300, 300), (104.0, 177.0, 123.0))
    face_net.setInput(blob)
    detections = face_net.forward()
    results = []

    #DUYỆT QUA TỪNG KHUÔN MẶT
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > 0.5:
            #Hình hộp bao quanh mặt
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            # Ko cho vẽ trật khuôn mặt
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            # Cắt mặt từ ảnh gốc
            face_roi_bgr = frame_bgr[startY:endY, startX:endX]
            
            #Nếu mặt nhỏ , nhiễu thì bỏ qua ko xử lý
            if face_roi_bgr.shape[0] < 10 or face_roi_bgr.shape[1] < 10:
                continue

            # Model Keras train bằng RGB, nên phải đưa RGB vào
            face_roi_rgb = cv2.cvtColor(face_roi_bgr, cv2.COLOR_BGR2RGB)
            processed_face = preprocess_face(face_roi_rgb)
            
            #Dự đoán khẩu trang
            if processed_face is not None:
                prediction = mask_model.predict(processed_face, verbose=0)
                score = prediction[0][0]
                print(f"[DEBUG] Score: {score:.4f}") 

                if score > 0.5:  
                    label = "Có khẩu trang"
                    color = "green"
                    conf_val = (1 - score) * 100
                else:            
                    label = "Không khẩu trang"
                    color = "red"
                    conf_val = score * 100

                results.append({
                    "box": [int(startX), int(startY), int(endX - startX), int(endY - startY)],
                    "label": label,
                    "color": color,
                    "confidence": f"{conf_val:.1f}%"
                })

    return jsonify(results)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, ssl_context='adhoc', debug=True)