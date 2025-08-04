import numpy as np
from tensorflow.keras.preprocessing import image
import os

from flask import Flask, render_template, request
app = Flask(__name__)

from tensorflow.keras.models import load_model
# ✅ Load model
model = load_model('model/model_densenet121_feses.h5')

# ✅ Tambahkan label 'Bukan Feses' ke daftar kelas
class_names = [
    'Coccidiosis',
    'Healthy',
    'Newcastle Disease (NCD)',
    'Salmonella',
    'Bukan Feses'
]

# ✅ Tambahkan deskripsi untuk setiap kelas
class_descriptions = {
    'Coccidiosis': 'Penyakit parasit usus yang umum menyerang burung puyuh, ditandai dengan diare berdarah dan penurunan nafsu makan.',
    'Healthy': 'Feses burung puyuh tampak normal dan tidak menunjukkan gejala penyakit. Kondisi burung sehat.',
    'Newcastle Disease (NCD)': 'Penyakit virus yang sangat menular, gejalanya termasuk diare hijau, kejang, dan penurunan produksi telur.',
    'Salmonella': 'Infeksi bakteri yang menyebabkan diare, lemas, dan bisa menyebar cepat antar burung di peternakan.',
    'Bukan Feses': 'Gambar yang diunggah tidak dikenali sebagai feses burung puyuh. Harap unggah gambar feses yang valid.'
}

def preprocess_image(file_path):
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/deteksi')
def deteksi():
    return render_template('deteksi.html')

@app.route('/tentang')
def tentang():
    return render_template('tentang.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No file uploaded"

    file = request.files['image']
    if file.filename == '':
        return "No file selected"

    file_path = os.path.join('static', file.filename)
    file.save(file_path)

    # Prediksi
    img_array = preprocess_image(file_path)
    prediction = model.predict(img_array)[0]
    predicted_index = np.argmax(prediction)
    predicted_label = class_names[predicted_index]
    confidence = round(float(prediction[predicted_index]) * 100, 2)
    description = class_descriptions.get(predicted_label, "Deskripsi tidak tersedia.")

    # ✅ Jika hasilnya "Bukan Feses", bisa buat tampilan berbeda atau peringatan
    if predicted_label == 'Bukan Feses':
        return render_template(
            'result.html',
            label=predicted_label,
            confidence=confidence,
            description=description,
            image_path=file_path,
            is_invalid=True  # bisa dipakai di HTML untuk beri peringatan visual
        )

    return render_template(
        'result.html',
        label=predicted_label,
        confidence=confidence,
        description=description,
        image_path=file_path,
        is_invalid=False
    )

if __name__ == '__main__':
    app.run(debug=True)