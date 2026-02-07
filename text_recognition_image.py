from PIL import Image
import pytesseract
import cv2
import numpy as np
import os
from datetime import datetime

class AdvancedImageTextRecognizer:
    def __init__(self, image_path, output_dir="ocr_outputs", language="tur"):
        self.image_path = image_path
        self.language = language
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.original_image = None
        self.gray_image = None
        self.processed_image = None
        self.recognized_text = ""

    def load_image(self):
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            raise FileNotFoundError("Image file could not be loaded.")
        return self.original_image

    def convert_to_grayscale(self):
        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        return self.gray_image

    def apply_noise_reduction(self):
        blurred = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        return blurred

    def apply_thresholding(self, blurred_image):
        thresh = cv2.adaptiveThreshold(
            blurred_image,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )
        return thresh

    def enhance_characters(self, threshold_image):
        kernel = np.ones((3, 3), np.uint8)
        morphed = cv2.morphologyEx(threshold_image, cv2.MORPH_CLOSE, kernel)
        return morphed

    def preprocess_for_ocr(self):
        self.convert_to_grayscale()
        blurred = self.apply_noise_reduction()
        thresholded = self.apply_thresholding(blurred)
        self.processed_image = self.enhance_characters(thresholded)
        return self.processed_image

    def recognize_text(self):
        pil_image = Image.fromarray(self.processed_image)
        custom_config = r"--oem 3 --psm 6"
        self.recognized_text = pytesseract.image_to_string(
            pil_image,
            lang=self.language,
            config=custom_config
        )
        return self.recognized_text

    def save_results(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.join(self.output_dir, timestamp)

        cv2.imwrite(f"{base_name}_original.jpg", self.original_image)
        cv2.imwrite(f"{base_name}_processed.jpg", self.processed_image)

        with open(f"{base_name}_text.txt", "w", encoding="utf-8") as f:
            f.write(self.recognized_text)

    def display_images(self):
        cv2.imshow("Original Image", self.original_image)
        cv2.imshow("Processed Image for OCR", self.processed_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def run(self):
        self.load_image()
        self.preprocess_for_ocr()
        self.recognize_text()
        self.save_results()
        self.display_images()
        print("Recognized Text:")
        print(self.recognized_text)


if __name__ == "__main__":
    image_path = "YourImg.jpeg"
    recognizer = AdvancedImageTextRecognizer(image_path=image_path, language="tur")
    recognizer.run()
