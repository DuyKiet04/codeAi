import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import CSVLogger # Thư viện để lưu bảng số liệu
import matplotlib.pyplot as plt
import os
# Tắt bớt các log không cần thiết của TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

#  Cấu hình các tham số 
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
EPOCHS = 25 
TRAIN_DIR = 'dataset/train'
VALID_DIR = 'dataset/validation'

# Kiểm tra thư mục dataset trước khi chạy
if not os.path.exists(TRAIN_DIR) or not os.path.exists(VALID_DIR):
    print("LOI: Khong tim thay thu muc 'dataset'. Hay kiem tra lai duong dan!")
    exit()

#  Tiền xử lý & Tăng cường dữ liệu  ---
train_datagen = ImageDataGenerator(
    rescale=1./255,         #Chuẩn hóa giá trị về [0,1]
    rotation_range=20,      #Xoay ảnh ngẫu nhiên 20 độ
    width_shift_range=0.2,  #Dịch chuyển sang ngang
    height_shift_range=0.2, #Dọc
    shear_range=0.2,        #Biến dạng ảnh
    zoom_range=0.2,         #Zoom
    horizontal_flip=True,   #Lật ảnh ngang
    fill_mode='nearest'     #Lấp đầy các vùng trống sau khi biến đổi
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary' 
)

validation_generator = validation_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# --- KIỂM TRA LOGIC NHÃN  ---
print("-" * 50)
print("CAC LOP DUOC GAN NHAN (Class Indices):")
print(train_generator.class_indices)
print("-" * 50)

# Xây dựng Kiến trúc Mô hình ---
model = Sequential([
    #lớp 1
    Conv2D(32, (3, 3), activation='relu',
            input_shape=(IMG_WIDTH, IMG_HEIGHT, 3), padding='same'),
    MaxPooling2D(pool_size=(2, 2)),
    #lớp 2
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),
    #lớp 3
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),
    #lớp kết luận
    Dense(512, activation='relu'),
    Dropout(0.5), #Chống học vẹt
    Dense(1, activation='sigmoid')
])

#  Biên dịch Mô hình 
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

#  Huấn luyện và Tự động lưu 
log_file = 'training_log.csv'
csv_logger = CSVLogger(log_file, append=False)

print(f"Bat dau huan luyen. Ket qua se duoc luu vao: {log_file}")
history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    callbacks=[csv_logger]
)

# ---  Lưu Mô hình ---
model.save('mask_detector.keras')
print("Da luu model vao file 'mask_detector.keras'")

# ---  Vẽ và Tự động lưu biểu đồ ---
try:
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(EPOCHS)

    plt.figure(figsize=(12, 5))
    
    # Biểu đồ Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend(loc='lower right')

    # Biểu đồ Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.legend(loc='upper right')

    # Lưu ảnh trước khi show (để tránh ảnh bị trắng)
    plt.savefig('result_chart.png')
    print("Da luu bieu do vao file 'result_chart.png'")
    plt.show()
except Exception as e:
    print(f"Loi khi ve bieu do: {e}")