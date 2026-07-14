"""
==================================================================================================
PROJE: Hayvan Tanıma Sistemi (AI2)
MODÜL: Çok Sınıflı Sinir Ağı Mimarisi ve Eğitim Hattı (`train_model.py`)
==================================================================================================

AÇIKLAMA:
    Bu modül, `ai` projesi kapsamında fotoğraflardaki hayvan türlerini (kedi, köpek vb.)
    tanımak üzere ResNet50 tabanlı bir Transfer Learning mimarisi kurar. Proje ana dizinindeki
    hazır `raw_dataset_ai2/train` ve `raw_dataset_ai2/test` dizinlerini kullanarak veri besleme
    boru hattını (Data Pipeline) yönetir. Çok sınıflı sınıflandırma kurallarına uygun olarak
    Softmax aktivasyonunu ve Crossentropy kayıp fonksiyonunu kullanır.

GİRDİLER (Inputs):
    - ../raw_dataset_ai2/train : Hayvan sınıflarına göre ayrılmış eğitim klasörleri
    - ../raw_dataset_ai2/test  : Hayvan sınıflarına göre ayrılmış test/doğrulama klasörleri

ÇIKTILAR (Outputs):
    - models/animal_detector.keras : Eğitim sonrasında üretilecek nihai hayvan tanıma model dosyası

==================================================================================================
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from pathlib import Path

# 1. Sabit Yapılandırma Parametreleri
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10  # Kontrollü ve yavaş başlangıç için 10 epoch
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "ai/raw_dataset_ai2"
MODEL_SAVE_PATH = BASE_DIR / "models" / "animal_detector.keras"


def load_animal_datasets():
    print("-> Hayvan tanıma veri yükleme boru hatları oluşturuluyor...")

    # Keras güncel standartlarına göre label_mode="int" olarak ayarlanmıştır
    train_ds = tf.keras.utils.image_dataset_from_directory(
        RAW_DATA_DIR / "train",
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=42
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        RAW_DATA_DIR / "test",
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=False
    )

    # Tespit edilen sınıf isimlerini ekrana basalım
    class_names = train_ds.class_names
    print(f"[+] Veri Setindeki Hayvan Sınıfları: {class_names}")

    # ResNet50 için piksel ön işlemesi ve normalizasyonu
    train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y))
    val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y))

    # Bellek optimizasyonları
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)

    return train_ds, val_ds, len(class_names)


def build_animal_model(num_classes):
    print(f"-> Çok Sınıflı ResNet50 Omurgası Yükleniyor (Sınıf Sayısı: {num_classes})...")

    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Temel özellikleri korumak için donduruyoruz

    # Çok sınıflı sınıflandırma için yeni katman başlığı (Classification Head)
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax")  # ÇOK SINIFLI İÇİN NİHAİ SOFTMAX
    ])

    # Modeli çok sınıflı kayıp fonksiyonu (Sparse ile etiketler int formatındayken doğrudan çalışır)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def start_animal_training(model, train_data, val_data):
    print(f"\n-> `ai` Hayvan Tanıma Modeli Eğitimi Başlatılıyor... Epoch: {EPOCHS}")

    checkpoint = ModelCheckpoint(
        filepath=str(MODEL_SAVE_PATH),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )

    # Eğitimi tetikliyoruz
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stopping, reduce_lr]
    )

    print(f"\n[BAŞARILI] Hayvan tanıma modeli eğitimi bitti. Ağırlıklar şuraya kaydedildi:\n{MODEL_SAVE_PATH}")
    return history


if __name__ == "__main__":
    # 1. Veriyi hazır klasörlerden yükle
    train_data, val_data, total_classes = load_animal_datasets()

    # 2. Modeli inşa et
    animal_model = build_animal_model(total_classes)

    # 3. Eğitimi başlat
    start_animal_training(animal_model, train_data, val_data)