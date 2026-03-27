# 🃏 TCG Card Scanner

A real-time trading card scanner using your laptop camera, Google Cloud Vision OCR, and live pricing from TCGPlayer.

Supports: **Pokémon** · **Magic: The Gathering** · **Yu-Gi-Oh!**

---

## How It Works

1. Your webcam streams to the browser via Flask
2. When you press **Scan**, OpenCV captures a frame
3. Google Cloud Vision reads the card name from the image
4. The app queries Pokémon TCG API / Scryfall / YGOPRODeck
5. Card info + TCGPlayer price is displayed instantly

---

## Setup

### 1. Configure Google Cloud Vision

- Create a Google Cloud project and enable the **Cloud Vision API**
- Create a service account key (JSON)
- Set `GOOGLE_APPLICATION_CREDENTIALS` to your key file path

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
python app.py
```

Then open your browser to: **http://localhost:5000**

---

## Usage

- Hold a card up to your camera with the **name inside the green guide box**
- Press **Scan Card** to identify it
- Or use **Manual Search** to type the card name directly

---

## APIs Used

| Game | API | Key Required? |
|------|-----|---------------|
| Pokémon | pokemontcg.io | Optional (higher rate limits) |
| Magic: The Gathering | scryfall.com | No |
| Yu-Gi-Oh! | ygoprodeck.com | No |

---

## Tips for Best Scans

- Use good, even lighting
- Hold the card **flat and still**
- Position the card name inside the green box
- Avoid glare on foil cards
- If OCR fails, use Manual Search instead
