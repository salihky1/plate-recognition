# plate-recognition

1. License Plate Recognition
Detects a vehicle license plate from an image and reads the plate text.
Features:
Grayscale conversion
Noise reduction with bilateral filter
Edge detection (Canny)
Contour detection and rectangle approximation
Masking and cropping of plate area
OCR with Tesseract
Run:
python license_plate_recognition.py
Input image:
plaka2.jpeg
2. Image Text Recognition
Reads text from a general image (document, sign, or screenshot).
Features:
Image loading with PIL
OCR using Tesseract
Turkish language support
Run:
python text_recognition_image.py
Input image:
yazıooku.jpeg
Installation
pip install opencv-python numpy pytesseract pillow imutils
Install Tesseract OCR:
Windows: https://github.com/tesseract-ocr/tesseract
macOS: brew install tesseract
Linux: sudo apt install tesseract-ocr
Notes
Works best with clear, high-contrast images.
OCR accuracy depends on image quality and lighting.
Language can be changed:
lang="tur"
Technologies
Python
OpenCV
NumPy
Pillow
pytesseract
