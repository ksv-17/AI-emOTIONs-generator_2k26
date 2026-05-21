from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace
import os
import random

# Serve images from genImages folder
app = Flask(__name__, static_folder="genImages", static_url_path="/images")
CORS(app)

# Map emotions → prompts
PROMPT_MAP = {
    "happy": "A joyful vibrant scene full of sunshine and flowers",
    "sad": "A rainy dark street with a lonely person walking",
    "angry": "A stormy sky with thunder and lightning",
    "surprise": "A magical glowing treasure chest opening in the dark",
    "fear": "A spooky haunted house with fog and shadows",
    "neutral": "A calm peaceful landscape with mountains and lakes",
    "disgust": "An abandoned messy room with broken furniture"
}

@app.route("/detect_emotion", methods=["POST"])
def detect_emotion():
    try:
        # Save uploaded image
        file = request.files["image"]
        img_path = "temp.jpg"
        file.save(img_path)

        # Detect emotion
        analysis = DeepFace.analyze(
            img_path=img_path,
            actions=['emotion'],
            enforce_detection=False
        )

        dominant_emotion = analysis[0]['dominant_emotion']
        print("detected emotion:", dominant_emotion)

        # Get prompt
        prompt = PROMPT_MAP.get(dominant_emotion, "A peaceful landscape")

        # Folder path
        folder_path = os.path.join("genImages", dominant_emotion)

        # Fallback if folder doesn't exist
        if not os.path.exists(folder_path):
            print("⚠️ Folder not found, using neutral")
            folder_path = os.path.join("genImages", "neutral")
            emotion_folder = "neutral"
        else:
            emotion_folder = dominant_emotion

        # Get image list
        images = [
            f for f in os.listdir(folder_path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

        if not images:
            return jsonify({"error": f"No images found in {folder_path}"}), 404

        # Pick random image
        selected_image = random.choice(images)

        # Build dynamic URL
        base_url = request.host_url.rstrip('/')
        image_url = f"{base_url}/images/{emotion_folder}/{selected_image}"

        return jsonify({
            "emotion": dominant_emotion,
            "prompt": prompt,
            "image_url": image_url
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 Flask server running at http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)