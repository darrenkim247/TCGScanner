from flask import Flask, render_template, Response, jsonify, request
import cv2
import base64
import requests
import threading
import numpy as np

app = Flask(__name__)

# ── Paste your Google Cloud Vision API key here ──
GOOGLE_API_KEY = "YOUR_API_KEY"

# Global state
camera = None
camera_lock = threading.Lock()
latest_frame = None        # most recent raw frame
detected_corners = None    # most recent card corners (in frame coordinates)

def get_camera():
    global camera
    if camera is None:
        camera = cv2.VideoCapture(0)
    return camera

def find_card_contour(frame):
    """Detect the largest rectangular contour (the card) in the frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 100)
    kernel = np.ones((3, 3), np.uint8)
    edged = cv2.dilate(edged, kernel, iterations=1)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    h, w = frame.shape[:2]
    min_area = (w * h) * 0.10

    for contour in contours[:5]:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            return approx
    return None

def order_points(pts):
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)]
    ], dtype="float32")

def warp_card(frame, corners):
    """Perspective-warp the detected card into a flat rectangle."""
    ordered = order_points(corners)
    tl, tr, br, bl = ordered
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]], dtype="float32")
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(frame, M, (width, height))

def generate_frames():
    """Stream clean camera frames (no overlays — canvas handles that in browser)."""
    global latest_frame, detected_corners
    cam = get_camera()
    while True:
        with camera_lock:
            success, frame = cam.read()
        if not success:
            break

        latest_frame = frame.copy()
        detected_corners = find_card_contour(frame)

        # Stream the clean frame with no drawings on it
        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

def clean_ocr_text(text):
    """Clean up OCR output to extract the most likely card name."""
    lines = text.split('\n')
    candidates = []
    for line in lines:
        line = line.strip()
        if len(line) < 3 or len(line) > 40:
            continue
        alpha_ratio = sum(c.isalpha() or c.isspace() for c in line) / len(line)
        if alpha_ratio < 0.6:
            continue
        if any(junk in line.lower() for junk in ['hp', 'www', 'http', '©', 'tm', '®']):
            continue
        candidates.append(line)
    return candidates[0] if candidates else None

def capture_and_ocr():
    """Warp detected card and send top strip to Google Vision."""
    global latest_frame, detected_corners
    if latest_frame is None:
        return None

    frame = latest_frame.copy()
    corners = detected_corners

    if corners is not None:
        try:
            warped = warp_card(frame, corners)
            h = warped.shape[0]
            scan_region = warped[0:int(h * 0.25), :]
        except Exception as e:
            print(f"Warp error: {e}")
            scan_region = _static_crop(frame)
    else:
        scan_region = _static_crop(frame)

    _, buffer = cv2.imencode('.jpg', scan_region)
    image_base64 = base64.b64encode(buffer).decode('utf-8')

    try:
        url = f"https://vision.googleapis.com/v1/images:annotate?key={GOOGLE_API_KEY}"
        payload = {
            "requests": [{
                "image": {"content": image_base64},
                "features": [{"type": "TEXT_DETECTION"}]
            }]
        }
        response = requests.post(url, json=payload, timeout=5)
        result = response.json()
        print(f"Full Google response: {result}")

        annotations = result.get("responses", [{}])[0].get("textAnnotations", [])
        if not annotations:
            return None

        full_text = annotations[0].get("description", "")
        print(f"Google Vision raw text: {full_text}")
        return clean_ocr_text(full_text)

    except Exception as e:
        print(f"Google Vision error: {e}")
        return None

def _static_crop(frame):
    h, w = frame.shape[:2]
    return frame[int(h * 0.08):int(h * 0.28), int(w * 0.08):int(w * 0.85)]

# ── Card API Lookups ──────────────────────────────────────────────

def search_pokemon(name):
    try:
        url = f"https://api.pokemontcg.io/v2/cards?q=name:{name}&pageSize=1"
        r = requests.get(url, timeout=5)
        data = r.json()
        if data.get("data"):
            card = data["data"][0]
            prices = card.get("tcgplayer", {}).get("prices", {})
            price = None
            for ptype in ["holofoil", "normal", "reverseHolofoil", "1stEditionHolofoil"]:
                if ptype in prices:
                    price = prices[ptype].get("market")
                    break
            return {
                "game": "Pokémon",
                "name": card.get("name"),
                "set": card.get("set", {}).get("name"),
                "rarity": card.get("rarity"),
                "image": card.get("images", {}).get("large"),
                "price": f"${price:.2f}" if price else "N/A",
                "tcgplayer_url": card.get("tcgplayer", {}).get("url", "https://www.tcgplayer.com")
            }
    except Exception as e:
        print(f"Pokémon API error: {e}")
    return None

def search_mtg(name):
    try:
        url = f"https://api.scryfall.com/cards/named?fuzzy={requests.utils.quote(name)}"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            card = r.json()
            prices = card.get("prices", {})
            price = prices.get("usd") or prices.get("usd_foil")
            purchase_url = card.get("purchase_uris", {}).get("tcgplayer", "https://www.tcgplayer.com")
            image = None
            if "image_uris" in card:
                image = card["image_uris"].get("normal")
            elif "card_faces" in card:
                image = card["card_faces"][0].get("image_uris", {}).get("normal")
            return {
                "game": "Magic: The Gathering",
                "name": card.get("name"),
                "set": card.get("set_name"),
                "rarity": card.get("rarity", "").capitalize(),
                "image": image,
                "price": f"${float(price):.2f}" if price else "N/A",
                "tcgplayer_url": purchase_url
            }
    except Exception as e:
        print(f"MTG API error: {e}")
    return None

def search_yugioh(name):
    try:
        url = f"https://db.ygoprodeck.com/api/v7/cardinfo.php?fname={requests.utils.quote(name)}"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            if data.get("data"):
                card = data["data"][0]
                image = card.get("card_images", [{}])[0].get("image_url")
                price_info = card.get("card_prices", [{}])[0]
                price = price_info.get("tcgplayer_price")
                tcg_url = f"https://www.tcgplayer.com/search/yugioh/product?q={requests.utils.quote(card.get('name',''))}"
                return {
                    "game": "Yu-Gi-Oh!",
                    "name": card.get("name"),
                    "set": card.get("card_sets", [{}])[0].get("set_name", "Unknown"),
                    "rarity": card.get("card_sets", [{}])[0].get("set_rarity", "Unknown"),
                    "image": image,
                    "price": f"${float(price):.2f}" if price else "N/A",
                    "tcgplayer_url": tcg_url
                }
    except Exception as e:
        print(f"YuGiOh API error: {e}")
    return None

def search_all_games(name):
    for search_fn in [search_pokemon, search_mtg, search_yugioh]:
        result = search_fn(name)
        if result:
            return result
    return None

# ── Routes ────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/detect')
def detect():
    """Return card corner coordinates + frame size for canvas overlay."""
    global detected_corners, latest_frame
    if latest_frame is None:
        return jsonify({"detected": False})

    fh, fw = latest_frame.shape[:2]

    if detected_corners is not None:
        pts = detected_corners.reshape(4, 2).tolist()
        return jsonify({
            "detected": True,
            "corners": pts,
            "frameWidth": fw,
            "frameHeight": fh
        })
    return jsonify({"detected": False, "frameWidth": fw, "frameHeight": fh})

@app.route('/scan', methods=['POST'])
def scan():
    card_name = capture_and_ocr()
    if not card_name:
        return jsonify({"error": "No card detected. Make sure the card is on a contrasting surface with good lighting."})
    result = search_all_games(card_name)
    if result:
        return jsonify(result)
    else:
        return jsonify({"error": f"No card found for '{card_name}'. Try manual search."})

@app.route('/search', methods=['POST'])
def manual_search():
    data = request.get_json()
    name = data.get("name", "").strip()
    game = data.get("game", "all")
    if not name:
        return jsonify({"error": "Please enter a card name."})
    if game == "pokemon":
        result = search_pokemon(name)
    elif game == "mtg":
        result = search_mtg(name)
    elif game == "yugioh":
        result = search_yugioh(name)
    else:
        result = search_all_games(name)
    if result:
        return jsonify(result)
    else:
        return jsonify({"error": f"No card found for '{name}'."})

if __name__ == '__main__':
    print("🃏 TCG Card Scanner running at http://localhost:5000")
    app.run(debug=True)