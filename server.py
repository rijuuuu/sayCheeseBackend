from flask import Flask, jsonify, Response, request
from flask_pymongo import MongoClient
import cv2
import numpy as np
import os
from flask_cors import CORS
import base64
from werkzeug.security import generate_password_hash, check_password_hash
from bson import ObjectId, Binary
import logging

app = Flask(__name__)
CORS(app)

# Logging
logging.basicConfig(level=logging.INFO)

# Environment Variables
connection = os.getenv("connection")
if not connection:
    raise RuntimeError("❌ MongoDB connection string not found in environment variable 'connection'.")

# MongoDB setup
client = MongoClient(connection)
db = client['sayCheeseDB']  # Database Name
userDB = db['users']  # User data
img = db['images']  # Images data

@app.route("/")
def sayCheese():
    return "Welcome to SayCheese"

# Signup
@app.route('/signUp', methods=['POST'])
def signUp():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    uniqueID = data.get("uniqueID")
    email = data.get("email")
    password = data.get("password")

    if not uniqueID or not email or not password:
        return jsonify({"error": "Missing fields"}), 400

    if userDB.find_one({'_id': uniqueID}) or userDB.find_one({'email': email}):
        return jsonify({"error": "This ID or email is already taken."}), 400

    hashed_password = generate_password_hash(password)
    userDB.insert_one({
        "_id": uniqueID,
        "email": email,
        "password": hashed_password
    })

    return jsonify({"message": "Signup successful!", "user": uniqueID}), 201

# Login
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    uniqueID = str(data.get("uniqueID"))
    password = data.get("password")

    if not uniqueID or not password:
        return jsonify({"error": "Missing fields"}), 400

    user = userDB.find_one({'_id': uniqueID})
    if not user:
        return jsonify({"error": "Invalid userID."}), 400

    if not check_password_hash(user["password"], password):
        return jsonify({"error": "Wrong password."}), 400

    return jsonify({"message": "Login successful!", "user": uniqueID}), 200

@app.route('/capture', methods=['POST'])
def handleCapture():
    try:
        data = request.get_json()
        userID = data.get("message")
        image_base64 = data.get("image")

        if not userID:
            return jsonify({"error": "Missing userID"}), 400
        if not image_base64:
            return jsonify({"error": "No image data received"}), 400

        # Decode base64 to numpy array
        header, encoded = image_base64.split(",", 1)
        img_bytes = base64.b64decode(encoded)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Failed to decode image"}), 400

        # Crop to 1:1
        h, w, _ = frame.shape
        mini, maxi = min(h, w), max(h, w)
        toBeCropped = round((maxi - mini) / 2)

        if maxi == h:
            frame = frame[toBeCropped:h - toBeCropped, :]
        else:
            frame = frame[:, toBeCropped:w - toBeCropped]

        # Encode back to jpg
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            return jsonify({"error": "Encoding failed"}), 500

        image_data = Binary(buffer.tobytes())
        filename = f"{userID}_ImageCaptured.jpg"

        inserted = img.insert_one({
            "filename": filename,
            "userID": userID,
            "image": image_data
        })

        logging.info(f"✅ Received image from {userID}, inserted ID: {inserted.inserted_id}")

        return jsonify({
            "message": "Image uploaded successfully",
            "imageId": str(inserted.inserted_id)
        }), 201

    except Exception as e:
        logging.error("❌ Capture error: %s", e)
        return jsonify({"error": str(e)}), 500

# Get image from DB
@app.route("/image/<id>", methods=["GET"])
def get_image(id):
    try:
        photo = img.find_one({"_id": ObjectId(id)})
        if not photo or "image" not in photo:
            return jsonify({"error": "Image not found"}), 404
        return Response(photo["image"], mimetype="image/jpeg")
    except Exception as e:
        logging.error("❌ Errors retrieving image: %s", e)
        return jsonify({"error": "Invalid ID"}), 400

if __name__ == "__main__":
    # app.run()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
