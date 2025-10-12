from flask import Flask, jsonify, Response, request
from flask_pymongo import MongoClient
import cv2
from dotenv import load_dotenv
import os
from flask_cors import CORS
import atexit
from werkzeug.security import generate_password_hash, check_password_hash
from bson import ObjectId, Binary

app = Flask(__name__)

load_dotenv()

connection = os.getenv("connection")
if not connection:
    raise RuntimeError("❌ MongoDB connection string not found in environment variable 'connection'.")

client = MongoClient(connection)
db = client['sayCheeseDB']  # Database Name
userDB = db['users'] # User data
img = db['images'] # Images data

CORS(app)

# Initialize camera
IS_LOCAL = os.getenv("IS_LOCAL", "true").lower() == "true"
camera = None
if IS_LOCAL:
    # Try multiple methods to open camera
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows
    if not camera.isOpened():
        print("⚠️ Could not open camera at index 0. Trying index 1...")
        camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print("⚠️ Could not open camera. Check your webcam or permissions.")
        camera = None
else:
    print("🌐 Running in cloud environment — camera disabled.")

smileTrue = 0

faceCascade = cv2.CascadeClassifier("Haar Cascade/haarcascade_frontalface_default.xml")
smileCascade = cv2.CascadeClassifier("Haar Cascade/haarcascade_smile.xml")

@app.route("/")
def sayCheese():
    return "Welcome to SayCheese"

# Stream video frames
def getFrames():
    global smileTrue
    if camera is None:
        print("⚠️ Camera not initialized. Skipping frame generation.")
        return
    while True:
        success, frame = camera.read()
        if not success or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.1, 5)
        smileTrue = 0

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)
            roi_gray = gray[y:y + h, x:x + w]
            smiles = smileCascade.detectMultiScale(roi_gray, 1.8, 20)

            if len(smiles) > 0:
                smileTrue = 1
                cv2.putText(frame, "Smiling", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Signup
@app.route('/signUp', methods=['GET', 'POST'])
def signUp():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    uniqueID = data.get("uniqueID")
    email = data.get("email")
    password = data.get("password")

    if not uniqueID or not email or not password:
        return jsonify({"error": "Missing fields"}), 400

    existing_userID = userDB.find_one({'_id': uniqueID})
    existing_mail = userDB.find_one({'email': email})
    if existing_userID or existing_mail:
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

    uniqueID = data.get("uniqueID")
    password = data.get("password")

    if not uniqueID or not password:
        return jsonify({"error": "Missing fields"}), 400

    user = userDB.find_one({'_id': uniqueID})
    if not user:
        return jsonify({"error": "Invalid userID."}), 400

    hashed_password = user.get("password")
    if not check_password_hash(hashed_password, password):
        return jsonify({"error": "Wrong password."}), 400

    print("✅ Logged in as", user)
    return jsonify({"message": "Login successful!", "user": uniqueID}), 200

# Showing video
@app.route('/video')
def video():
    if camera is None:
        return jsonify({"error": "Camera not available"}), 503
    return Response(getFrames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Smile status
@app.route('/smileStatus')
def smileStatus():
    global smileTrue
    return jsonify({"smile": bool(smileTrue)})

# Capturing the image
@app.route('/capture', methods=['POST'])
def handleCapture():
    if camera is None:
        return jsonify({"error": "Camera not available"}), 503

    success, frame = camera.read()
    if not success or frame is None:
        return jsonify({"error": "Failed to capture frame"}), 500
    
    h, w, _ = frame.shape
    mini, maxi = min(h, w), max(h, w)
    toBeCropped = round((maxi - mini) / 2)
    
    if maxi == h:
        frame = frame[toBeCropped:h - toBeCropped, :]
    else:
        frame = frame[:, toBeCropped:w - toBeCropped]

    ret, buffer = cv2.imencode('.jpg', frame)
    if not ret:
        return jsonify({"error": "Encoding failed"}), 500

    image_data = Binary(buffer.tobytes())

    data = request.get_json()
    userID = data.get("message")
    if not userID:
        return jsonify({"error": "Missing userID"}), 400

    filename = f"{userID}_ImageCaptured.jpg"
    
    inserted = img.insert_one({
        "filename": filename,
        "userID": userID,
        "image": image_data
    })

    return jsonify({
        "message": "Image uploaded successfully",
        "imageId": str(inserted.inserted_id)
    }), 201

# Getting the image
@app.route("/image/<id>", methods=["GET"])
def get_image(id):
    try:
        photo = img.find_one({"_id": ObjectId(id)})
        if not photo or "image" not in photo:
            return jsonify({"error": "Image not found"}), 404
        return Response(photo["image"], mimetype="image/jpeg")
    except Exception as e:
        print("❌ Errors retrieving image:", e)
        return jsonify({"error": "Invalid ID"}), 400

def cleanup():
    if camera and camera.isOpened():
        camera.release()
    cv2.destroyAllWindows()

atexit.register(cleanup)

if __name__ == "__main__":
    # Disable debug to avoid double camera initialization
    app.run(host="0.0.0.0", debug=False)
from flask import Flask, jsonify, Response, request
from flask_pymongo import MongoClient
import cv2
from dotenv import load_dotenv
import os
from flask_cors import CORS
import atexit
from werkzeug.security import generate_password_hash, check_password_hash
from bson import ObjectId, Binary

app = Flask(__name__)

load_dotenv()

connection = os.getenv("connection")
if not connection:
    raise RuntimeError("❌ MongoDB connection string not found in environment variable 'connection'.")

client = MongoClient(connection)
db = client['sayCheeseDB']  # Database Name
userDB = db['users'] # User data
img = db['images'] # Images data

CORS(app)

# Initialize camera
IS_LOCAL = os.getenv("IS_LOCAL", "true").lower() == "true"
camera = None
if IS_LOCAL:
    # Try multiple methods to open camera
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW helps on Windows
    if not camera.isOpened():
        print("⚠️ Could not open camera at index 0. Trying index 1...")
        camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print("⚠️ Could not open camera. Check your webcam or permissions.")
        camera = None
else:
    print("🌐 Running in cloud environment — camera disabled.")

smileTrue = 0

faceCascade = cv2.CascadeClassifier("Haar Cascade/haarcascade_frontalface_default.xml")
smileCascade = cv2.CascadeClassifier("Haar Cascade/haarcascade_smile.xml")

@app.route("/")
def sayCheese():
    return "Welcome to SayCheese"

# Stream video frames
def getFrames():
    global smileTrue
    if camera is None:
        print("⚠️ Camera not initialized. Skipping frame generation.")
        return
    while True:
        success, frame = camera.read()
        if not success or frame is None:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.1, 5)
        smileTrue = 0

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 1)
            roi_gray = gray[y:y + h, x:x + w]
            smiles = smileCascade.detectMultiScale(roi_gray, 1.8, 20)

            if len(smiles) > 0:
                smileTrue = 1
                cv2.putText(frame, "Smiling", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Signup
@app.route('/signUp', methods=['GET', 'POST'])
def signUp():
    data = request.get_json()
    if not data:
        return jsonify({"error": "No JSON received"}), 400

    uniqueID = data.get("uniqueID")
    email = data.get("email")
    password = data.get("password")

    if not uniqueID or not email or not password:
        return jsonify({"error": "Missing fields"}), 400

    existing_userID = userDB.find_one({'_id': uniqueID})
    existing_mail = userDB.find_one({'email': email})
    if existing_userID or existing_mail:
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

    uniqueID = data.get("uniqueID")
    password = data.get("password")

    if not uniqueID or not password:
        return jsonify({"error": "Missing fields"}), 400

    user = userDB.find_one({'_id': uniqueID})
    if not user:
        return jsonify({"error": "Invalid userID."}), 400

    hashed_password = user.get("password")
    if not check_password_hash(hashed_password, password):
        return jsonify({"error": "Wrong password."}), 400

    print("✅ Logged in as", user)
    return jsonify({"message": "Login successful!", "user": uniqueID}), 200

# Showing video
@app.route('/video')
def video():
    if camera is None:
        return jsonify({"error": "Camera not available"}), 503
    return Response(getFrames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Smile status
@app.route('/smileStatus')
def smileStatus():
    global smileTrue
    return jsonify({"smile": bool(smileTrue)})

# Capturing the image
@app.route('/capture', methods=['POST'])
def handleCapture():
    if camera is None:
        return jsonify({"error": "Camera not available"}), 503

    success, frame = camera.read()
    if not success or frame is None:
        return jsonify({"error": "Failed to capture frame"}), 500
    
    h, w, _ = frame.shape
    mini, maxi = min(h, w), max(h, w)
    toBeCropped = round((maxi - mini) / 2)
    
    if maxi == h:
        frame = frame[toBeCropped:h - toBeCropped, :]
    else:
        frame = frame[:, toBeCropped:w - toBeCropped]

    ret, buffer = cv2.imencode('.jpg', frame)
    if not ret:
        return jsonify({"error": "Encoding failed"}), 500

    image_data = Binary(buffer.tobytes())

    data = request.get_json()
    userID = data.get("message")
    if not userID:
        return jsonify({"error": "Missing userID"}), 400

    filename = f"{userID}_ImageCaptured.jpg"
    
    inserted = img.insert_one({
        "filename": filename,
        "userID": userID,
        "image": image_data
    })

    return jsonify({
        "message": "Image uploaded successfully",
        "imageId": str(inserted.inserted_id)
    }), 201

# Getting the image
@app.route("/image/<id>", methods=["GET"])
def get_image(id):
    try:
        photo = img.find_one({"_id": ObjectId(id)})
        if not photo or "image" not in photo:
            return jsonify({"error": "Image not found"}), 404
        return Response(photo["image"], mimetype="image/jpeg")
    except Exception as e:
        print("❌ Errors retrieving image:", e)
        return jsonify({"error": "Invalid ID"}), 400

def cleanup():
    if camera and camera.isOpened():
        camera.release()
    cv2.destroyAllWindows()

atexit.register(cleanup)

if __name__ == "__main__":
    # Disable debug to avoid double camera initialization
    app.run(host="0.0.0.0")
