# 🌾 CropSpectra - AI-Powered Crop Disease Detection

**CropSpectra** detects diseases in **Tomato, Potato and Bell Pepper** leaves from a photo, using a deep-learning model (MobileNetV2 transfer learning) trained on the PlantVillage dataset, served with lightweight TensorFlow Lite (LiteRT) so it runs in about 100 MB of RAM. Results can be read aloud and translated into Hindi, Bengali, Marathi and Bhojpuri.

This is a cleaned-up and bug-fixed version of the original [CropSpectra_](https://github.com/Happy0936/CropSpectra_) project. See [What changed in v2](#-what-changed-in-v2).

🌐 **Live app:** https://cropspectra-v2.onrender.com (demo login: `crop` / `crop`; the free server sleeps when idle, so the first load can take up to a minute)

🎬 **Demo video:** [Google Drive](https://drive.google.com/file/d/1mtTWTxgSH-9ywMLUkEI0A8AfShqNm6MB/view?usp=sharing)

---

## 🚀 Features

- **Disease detection**: 15 classes (10 tomato, 3 potato, 2 bell pepper, healthy leaves included), with a confidence score
- **"Is this a crop leaf?" check**: images that don't look like any training image are rejected instead of getting a random disease
- **Disease details**: description, symptoms, treatment and prevention for every class
- **Text-to-speech**: listen to the result (gTTS)
- **Translation**: Hindi, Bengali, Marathi, Bhojpuri, with speech for each. Disease texts use built-in translations (in `translations/`), so they work instantly with no outside service; any other text goes to Google Translate, then the free MyMemory API
- **User accounts**: sign up / log in, passwords hashed with bcrypt

## 🌱 Supported classes

| Crop | Classes |
|------|---------|
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Bell Pepper | Bacterial Spot, Healthy |

---

## 🛠️ Run it locally

Needs **Python 3.10 - 3.12** (3.11 recommended).

```bash
git clone https://github.com/Happy0936/CropSpectra-v2.git
cd CropSpectra-v2
python -m venv venv
# Windows:      venv\Scripts\activate
# Linux/macOS:  source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000, log in with the demo account **`crop` / `crop`** (or sign up for your own), and go to **Predict**.

Translation and speech need internet.

### Environment variables

| Variable | Purpose |
|----------|---------|
| `SECRET_KEY` | Signs login sessions. **Set this in production.** If unset, a random key is made at start-up (users are logged out on restart). |
| `PORT` | Port to listen on (default 5000). |
| `FLASK_DEBUG` | Set to `1` for debug mode locally. Never in production. |
| `DEMO_LOGIN` | Set to `0` to remove the `crop` / `crop` demo account. On by default. |
| `MYMEMORY_EMAIL` | Optional. Your email, sent to the MyMemory translation API to raise its free limit from 5,000 to 50,000 characters a day. |

---

## 📂 Project structure

```
CropSpectra-v2/
├── app.py                     # Flask app: routes, prediction, TTS, translation
├── crop_disease_model.tflite  # The model the app runs (TensorFlow Lite, 4.8 MB)
├── crop_disease_model.h5      # Original trained Keras model (MobileNetV2 + Dense layers)
├── train_features.npy         # Feature vectors of the 6,370 training images (for the "is this a leaf?" check)
├── classes.json               # Model output index -> class name (17 entries, see below)
├── disease_info.json       # Description / symptoms / treatment / prevention per class
├── generate_classes.py     # Builds classes.json from a dataset folder
├── tools/convert_to_tflite.py  # Re-creates the .tflite model from the .h5 after retraining
├── requirements.txt
├── render.yaml             # Render deployment (Blueprint)
├── Procfile, Dockerfile    # Heroku-style / Docker hosts
├── templates/              # HTML pages
└── static/                 # CSS; uploads/ and audio/ are created at runtime
```

`users.db`, `feedback.csv`, `static/uploads/` and `static/audio/` are created when the app runs and are git-ignored, because they hold user data.

---

## 🔧 What changed in v2

**Prediction fixes**
- The model has 17 outputs, but two "classes" were stray folders in the dataset directory (`.ipynb_checkpoints` and a nested `PlantVillage` copy). The app now masks them out, so the answer is always one of the 15 real classes. `generate_classes.py` now skips such folders, so a retrained model gets exactly 15 outputs.
- Treatment and prevention are lists. They were sent to speech and translation as Python list text (`['...', '...']`); they are now joined properly.
- The "not a valid crop image" result no longer shows `N`, `/`, `A` as list items.
- Shows a confidence percentage and readable class names (`Tomato - Early Blight` instead of `Tomato_Early_blight`).
- The image is preprocessed once and shared by both models.

**Lighter deployment**
- The model runs with TensorFlow Lite (LiteRT) instead of full TensorFlow. The classifier's own MobileNetV2 already produces the features for the "is this a leaf?" check, so the second MobileNetV2 is gone. Memory drops from over 512 MB to about 100 MB, with the same predictions.
- Feature vectors are stored pre-normalised as float16 `.npy` (16 MB instead of a 32 MB pickle); scikit-learn and TensorFlow are no longer needed to run the app.

**Security fixes**
- The hardcoded `crop` / `crop` bypass in the login code is replaced by a normal demo account (bcrypt-hashed, re-created at start-up, can be switched off with `DEMO_LOGIN=0`).
- The session secret key comes from `SECRET_KEY` instead of the public `"supersecretkey"`.
- Uploads: file names are sanitised (`secure_filename`) and given a random prefix (no path tricks, no users overwriting each other's images); only image types are accepted; 8 MB size limit; unreadable images give a friendly error.
- Every speech request gets its own audio file, so users no longer hear each other's results. Old audio files are deleted after an hour.
- Prediction data is passed to JavaScript with `tojson`, so quotes in text can't break the page.
- Login gives the same message for an unknown user and a wrong password.
- Debug mode is off unless `FLASK_DEBUG=1`.

**Repo clean-up**
- Removed the committed `venv/` (about 2,100 files), the user database, feedback data, uploaded images and generated audio.
- Resolved leftover git merge-conflict markers in `static/style.css` and `generate_classes.py`.
- Removed unused dependencies (pandas, opencv, keras, libclang), the unused `train_labels.pkl`, and the stray `tempCodeRunnerFile.py`.
- Upload/audio folders are created at start-up, so the app also works under gunicorn.

## ☁️ Deployment (Render, free plan)

The app fits Render's free plan (512 MB RAM): it uses about 100 MB.

1. Sign in at https://dashboard.render.com with GitHub.
2. Click **New → Blueprint**, pick this repository, and click **Apply**. `render.yaml` sets everything up, including a random `SECRET_KEY`.
3. Wait for the build (about 3-5 minutes); the app's URL is shown at the top of the service page.

Things to know about the free plan:
- The app **sleeps after 15 minutes without visitors**; the next visit takes about a minute to wake it up.
- The disk is not permanent: **accounts and feedback are wiped** on every restart or redeploy. For permanent accounts, connect a database (e.g. Render PostgreSQL).

The `Dockerfile` also runs the app on any Docker host.

## 🙏 Acknowledgments

PlantVillage dataset · TensorFlow & Keras · Flask · gTTS · deep-translator


## Author

**Happy Kumari** ([@Happy0936](https://github.com/Happy0936))
