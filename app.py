import os
import uuid
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

app = Flask(__name__)

# LOAD MODEL CNN
# ==========================
MODEL_PATH = "tomato_disease_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

print("=================================")
print("Model berhasil dimuat")
print("Output Shape :", model.output_shape)
print("=================================")

# ==========================
# NAMA KELAS (urutan harus sama persis dengan saat training)
# ==========================
CLASS_NAMES = [
    'Bacterial_spot',
    'Early_blight',
    'Healthy',
    'Late_blight',
    'Leaf_Mold',
    'Mosaic_virus',
    'Septoria_leaf_spot',
    'Spider_mites Two-spotted_spider_mite',
    'Target_Spot',
    'Yellow_Leaf_Curl_Virus'
]

for i, nama in enumerate(CLASS_NAMES):
    print(f"  {i}. {nama}")
print("=================================")

n_model_outputs = model.output_shape[-1]
if n_model_outputs != len(CLASS_NAMES):
    raise ValueError(
        f"Jumlah kelas ({len(CLASS_NAMES)}) tidak cocok dengan jumlah output model "
        f"({n_model_outputs}). Cek kembali urutan/isi CLASS_NAMES."
    )

DISEASE_INFO = {
    "Bacterial_spot": {
        "description": "Penyakit yang disebabkan oleh bakteri Xanthomonas. Ditandai bercak kecil berwarna coklat pada daun.",
        "solution": "Gunakan benih sehat, buang daun terinfeksi, dan gunakan bakterisida."
    },
    "Early_blight": {
        "description": "Penyakit akibat jamur Alternaria solani yang menyebabkan bercak melingkar pada daun.",
        "solution": "Gunakan fungisida dan lakukan rotasi tanaman."
    },
    "Healthy": {
        "description": "Daun tomat dalam kondisi sehat dan tidak terdeteksi penyakit.",
        "solution": "Pertahankan perawatan dan pemupukan yang baik."
    },
    "Late_blight": {
        "description": "Penyakit akibat jamur Phytophthora infestans yang menyebabkan bercak coklat kehitaman pada daun.",
        "solution": "Gunakan fungisida, kurangi kelembaban, dan buang bagian tanaman yang terinfeksi."
    },
    "Leaf_Mold": {
        "description": "Penyakit yang menyebabkan bercak kuning pada permukaan daun dan jamur di bagian bawah daun.",
        "solution": "Kurangi kelembaban dan gunakan fungisida."
    },
    "Mosaic_virus": {
        "description": "Penyakit virus yang menyebabkan pola belang hijau-kuning pada daun.",
        "solution": "Cabut tanaman yang terinfeksi dan kendalikan serangga pembawa virus."
    },
    "Septoria_leaf_spot": {
        "description": "Penyakit jamur yang menyebabkan bercak kecil abu-abu dengan tepi gelap.",
        "solution": "Buang daun yang terinfeksi dan gunakan fungisida."
    },
    "Spider_mites Two-spotted_spider_mite": {
        "description": "Serangan tungau yang menyebabkan daun menguning dan mengering.",
        "solution": "Gunakan akarisida dan jaga kelembaban tanaman."
    },
    "Target_Spot": {
        "description": "Penyakit jamur yang menyebabkan bercak berbentuk lingkaran konsentris.",
        "solution": "Gunakan fungisida dan sanitasi lahan."
    },
    "Yellow_Leaf_Curl_Virus": {
        "description": "Penyakit virus yang menyebabkan daun menguning dan menggulung.",
        "solution": "Kendalikan kutu kebul dan gunakan varietas tahan virus."
    }
}

IMG_HEIGHT = 128
IMG_WIDTH = 128

# Confidence minimal (%) supaya prediksi dianggap valid. Di bawah ini,
# gambar dianggap tidak dikenali model (kemungkinan bukan daun tomat).
MIN_CONFIDENCE_PERCENT = 70

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )

# VALIDASI "APAKAH INI DAUN TOMAT?" — cek kemiripan warna ke warna khas
# daun tomat (hijau sedang-tua), bukan sekadar "ada warna hijau"
MIN_LEAF_COLOR_RATIO = 0.10  # minimal 10% piksel harus mirip warna daun tomat
 
# Warna referensi daun tomat sehat (RGB) dan toleransi jaraknya
TOMATO_LEAF_COLOR = np.array([62, 111, 50])
COLOR_TOLERANCE = 75  # jarak Euclidean maksimal dari warna referensi


def is_likely_leaf_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((100, 100))
    pixels = np.array(img).astype(np.int32)

    # Jarak tiap piksel ke warna referensi daun tomat
    diff = pixels - TOMATO_LEAF_COLOR
    distance = np.sqrt(np.sum(diff ** 2, axis=2))

    is_tomato_leaf_color = distance <= COLOR_TOLERANCE

    ratio = float(np.sum(is_tomato_leaf_color)) / float(is_tomato_leaf_color.size)
    return ratio >= MIN_LEAF_COLOR_RATIO, ratio

# PREPROCESS IMAGE UNTUK MODEL PENYAKIT
# ==========================
def preprocess_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = tf.keras.utils.img_to_array(img)

    # Tidak dibagi 255 jika model sudah punya layer Rescaling internal.
    # Kalau tidak punya, aktifkan: img_array = img_array / 255.0

    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# HALAMAN UTAMA
# ==========================
@app.route("/")
def home():
    return render_template("index.html")


# ==========================
# PREDIKSI
# ==========================
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return render_template(
            "index.html",
            prediction="Tidak ada file yang diupload"
        )

    file = request.files["image"]

    if file.filename == "":
        return render_template(
            "index.html",
            prediction="Pilih gambar terlebih dahulu"
        )

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            prediction="Format file tidak didukung. Gunakan PNG, JPG, JPEG, atau WEBP."
        )

    filepath = None
    try:
        original_name = secure_filename(file.filename)
        ext = original_name.rsplit(".", 1)[1].lower()
        unique_name = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)

        file.save(filepath)

        # Validasi file benar-benar gambar yang bisa dibuka
        try:
            with Image.open(filepath) as img_check:
                img_check.verify()
        except UnidentifiedImageError:
            os.remove(filepath)
            return render_template(
                "index.html",
                prediction="File yang diupload bukan gambar yang valid."
            )

        # VALIDASI: apakah ini terlihat seperti daun?
        # ============================================
        is_leaf, leaf_ratio = is_likely_leaf_image(filepath)

        print("\n==============================")
        print("VALIDASI GAMBAR DAUN")
        print("==============================")
        print(f"Rasio warna daun : {leaf_ratio:.2%}")
        print(f"Ambang batas     : {MIN_LEAF_COLOR_RATIO:.0%}")
        print(f"Lolos validasi   : {is_leaf}")
        print("==============================")

        if not is_leaf:
            return render_template(
                "index.html",
                prediction=(
                    "Gambar yang diupload tidak terdeteksi sebagai daun tomat. "
                    "Mohon upload foto daun yang jelas."
                ),
                image_path="/" + filepath.replace("\\", "/")
            )

        # Preprocessing untuk model penyakit
        img_array = preprocess_image(filepath)

        print("\n==============================")
        print("INFO GAMBAR")
        print("==============================")
        print("Shape :", img_array.shape)
        print("Min   :", img_array.min())
        print("Max   :", img_array.max())
        print("==============================")

        # Prediksi
        predictions = model.predict(img_array, verbose=0)
        score = predictions[0]

        print("HASIL PREDIKSI")
        print("==============================")
        sorted_idx = np.argsort(score)[::-1]
        for i in sorted_idx:
            print(f"{CLASS_NAMES[i]:45s} : {score[i]:.6f}")

        predicted_index = int(np.argmax(score))
        predicted_class = CLASS_NAMES[predicted_index]

        disease_info = DISEASE_INFO.get(predicted_class, {})
        disease_description = disease_info.get("description", "Deskripsi tidak tersedia.")
        disease_solution = disease_info.get("solution", "Solusi tidak tersedia.")

        confidence = round(float(np.max(score)) * 100, 2)

        # Kalau model tidak cukup yakin (confidence rendah), kemungkinan
        # gambar bukan daun tomat -- model tidak mengenali polanya.
        if confidence < MIN_CONFIDENCE_PERCENT:
            print(f"DITOLAK: confidence {confidence}% di bawah ambang {MIN_CONFIDENCE_PERCENT}%")
            return render_template(
                "index.html",
                prediction=(
                    "Gambar tidak dikenali sebagai daun tomat "
                    "Mohon upload foto daun tomat yang jelas."
                ),
                image_path="/" + filepath.replace("\\", "/")
            )

        top3 = [
            {
                "label": CLASS_NAMES[i],
                "confidence": round(float(score[i]) * 100, 2)
            }
            for i in sorted_idx[:3]
        ]

        print("------------------------------")
        print("Index Prediksi :", predicted_index)
        print("Nama Penyakit  :", predicted_class)
        print("Confidence     :", confidence, "%")
        print("==============================\n")

        return render_template(
            "index.html",
            prediction=predicted_class,
            confidence=confidence,
            description=disease_description,
            solution=disease_solution,
            top3=top3,
            image_path="/" + filepath.replace("\\", "/")
        )

    except Exception as e:
        print("ERROR :", str(e))
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )

# RUN FLASK
# ==========================
if __name__ == "__main__":
    app.run(debug=True)