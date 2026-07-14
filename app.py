"""
==================================================================================================
PROJE: Hayvan Tanıma Sistemi (AI2)
MODÜL: Bağımsız Giriş Noktası ve Controller Katmanı (`app.py`)
==================================================================================================

AÇIKLAMA:
    Bu modül, `ai` projesinin bağımsız web arayüzünü yöneten Controller katmanıdır.
    Kullanıcıdan alınan hayvan fotoğrafını doğrular, geçici olarak kaydeder, eğitilmiş
    `animal_detector.keras` model servisine gönderir ve tahmin edilen hayvan ismini
    arayüze yansıtır.

GİRDİLER (Inputs):
    - Kullanıcının web arayüzü (index.html) üzerinden yüklediği ham hayvan görseli.

ÇIKTILAR (Outputs):
    - Hayvan tanıma sonuçlarını gösteren dinamik HTML render çıktıları.

==================================================================================================
"""

import os
import time
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from pathlib import Path

# Servis modülümüzü içe aktarıyoruz
from services.animal_prediction_service import AnimalPredictionService

app = Flask(__name__, template_folder='templates', static_folder='static')
app.secret_key = 'ai-animal-detection-secret-key'

# Dizinlerin ayarlanması

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"
MODEL_PATH = BASE_DIR / "models" / "animal_detector.keras"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp'}

# AI Tahmin Servisinin konfigüre edilmesi
# Eğitim bittiğinde models/animal_detector.keras dosyasını okuyacak
animal_service = AnimalPredictionService(model_path=str(MODEL_PATH))


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET'])
def index():
    """Hayvan fotoğrafı yükleme ekranı."""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Görseli işler, AI servisine gönderir ve sonucu ekrana basar."""
    if 'image' not in request.files:
        flash('İstekte dosya bulunamadı.', 'error')
        return redirect(url_for('index'))

    file = request.files['image']

    if file.filename == '':
        flash('Lütfen bir hayvan fotoğrafı seçin.', 'error')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        secure_name = secure_filename(file.filename)
        stored_filename = f"ai2_{int(time.time())}_{secure_name}"
        file_path = UPLOAD_FOLDER / stored_filename

        try:
            # Görseli arayüzde gösterebilmek için static/uploads altına kaydediyoruz
            file.save(str(file_path))

            # --- GERÇEK YAPAY ZEKA TAHMİNİ ---
            animal_name, confidence_score, processing_time = animal_service.predict_animal(str(file_path))

            # Sonuçları render sayfasına aktarmak üzere bir sözlük yapısında topluyoruz
            result_data = {
                "animal_name": animal_name,
                "confidence_score": confidence_score,
                "processing_time": processing_time,
                "stored_filename": stored_filename,
                "original_filename": file.filename
            }

            return render_template('result.html', data=result_data)

        except Exception as e:
            if os.path.exists(str(file_path)):
                os.remove(str(file_path))
            flash(f'Analiz sırasında bir hata oluştu: {str(e)}', 'error')
            return redirect(url_for('index'))
    else:
        flash('Desteklenmeyen dosya formatı! (PNG, JPG, JPEG, BMP)', 'error')
        return redirect(url_for('index'))


if __name__ == '__main__':
    # ai1 projesi 5000 portunu kullandığı için çakışmaması adına bu projeyi 5001 portunda açıyoruz
    app.run(port=5001, debug=True)