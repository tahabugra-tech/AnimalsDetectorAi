"""
==================================================================================================
PROJE: Hayvan Tanıma Sistemi (AI2)
MODÜL: Hayvan Tahmin ve Sınıflandırma Servisi (`animal_prediction_service.py`)
==================================================================================================

AÇIKLAMA:
    Bu modül, `ai` projesinin iş mantığı (Business Logic) katmanıdır. Flask Controller katmanından
    gelen hayvan görselini ResNet50 standartlarına göre ön işler (RGB dönüşümü, 224x224 boyutlandırma
    ve piksel normalizasyonu) ve eğitilen `animal_detector.keras` modelini koşturur. Modelin sayısal
    indeks çıktısını (0-79) gerçek hayvan isimlerine eşler.

GİRDİLER (Inputs):
    - file_path (str) : Analiz edilecek hayvan görselinin diskteki geçici yolu.
    - model_path (str): `train_model.py` tarafından üretilen `.keras` modelinin tam yolu.

ÇIKTILAR (Outputs):
    - animal_name (str)      : En yüksek olasılığa sahip hayvan sınıfının ismi (Örn: "Cheetah").
    - confidence_score (float): Tahminin yüzde (%) cinsinden doğruluk payı.
    - processing_time (float) : Analizin saniye cinsinden tamamlanma süresi.

==================================================================================================
"""

import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input


class AnimalPredictionService:
    def __init__(self, model_path):
        self.model_path = model_path
        self._model = None

        # Veri setindeki 80 sınıfın alfabetik indeks listesi (Eşleşmenin doğru olması için)
        self.class_names = [
            'Bear', 'Brown bear', 'Bull', 'Butterfly', 'Camel', 'Canary', 'Caterpillar', 'Cattle',
            'Centipede', 'Cheetah', 'Chicken', 'Crab', 'Crocodile', 'Deer', 'Duck', 'Eagle',
            'Elephant', 'Fish', 'Fox', 'Frog', 'Giraffe', 'Goat', 'Goldfish', 'Goose', 'Hamster',
            'Harbor seal', 'Hedgehog', 'Hippopotamus', 'Horse', 'Jaguar', 'Jellyfish', 'Kangaroo',
            'Koala', 'Ladybug', 'Leopard', 'Lion', 'Lizard', 'Lynx', 'Magpie', 'Monkey',
            'Moths and butterflies', 'Mouse', 'Mule', 'Ostrich', 'Otter', 'Owl', 'Panda', 'Parrot',
            'Penguin', 'Pig', 'Polar bear', 'Rabbit', 'Raccoon', 'Raven', 'Red panda', 'Rhinoceros',
            'Scorpion', 'Sea lion', 'Sea turtle', 'Seahorse', 'Shark', 'Sheep', 'Shrimp', 'Snail',
            'Snake', 'Sparrow', 'Spider', 'Squid', 'Squirrel', 'Starfish', 'Swan', 'Tick',
            'Tiger', 'Tortoise', 'Turkey', 'Turtle', 'Whale', 'Woodpecker', 'Worm', 'Zebra'
        ]

    def _get_model(self):
        """Modeli belleğe bir kez yükler (Singleton Tasarım Yaklaşımı)."""
        if self._model is None:
            print(f"-> Eğitilmiş Hayvan Tanıma Modeli belleğe yükleniyor: {self.model_path}")
            self._model = tf.keras.models.load_model(self.model_path)
        return self._model

    def predict_animal(self, file_path):
        """Görseli ön işler ve 80 sınıf arasından hayvan tahminini gerçekleştirir."""
        start_time = time.time()

        # 1. Görseli 224x224 boyutunda ve RGB olarak diskten yükleme
        img = image.load_img(file_path, target_size=(224, 224), color_mode="rgb")

        # 2. Sayısal diziye (Array) dönüştürme
        img_array = image.img_to_array(img)

        # 3. Batch boyutu ekleme (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)

        # 4. ResNet50 piksel normalizasyonunu uygulama (Tensor üretimi)
        prepared_tensor = preprocess_input(img_array)

        # 5. Modeli çağırıp çıkarım (Inference) yapma
        model = self._get_model()
        predictions_distribution = model.predict(prepared_tensor)[0]  # Softmax çıktısı olarak 80 adet olasılık döner

        # 6. En yüksek olasılıklı indeks değerini ve değerin kendisini bulma
        best_index = np.argmax(predictions_distribution)
        highest_probability = predictions_distribution[best_index]

        # 7. İndeksi gerçek hayvan ismine ve güven skoruna dönüştürme
        animal_name = self.class_names[best_index]
        confidence_score = round(float(highest_probability) * 100, 2)

        processing_time = round(time.time() - start_time, 4)

        return animal_name, confidence_score, processing_time