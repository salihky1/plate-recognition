import cv2
import numpy as np
import pytesseract
import imutils
import os
from datetime import datetime

class AdvancedLicensePlateRecognizer:
    def __init__(self, image_path, output_dir="outputs"):
        self.image_path = image_path
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

        self.original_image = None
        self.gray_image = None
        self.filtered_image = None
        self.edges = None
        self.plate_contour = None
        self.mask = None
        self.cropped_plate = None
        self.recognized_text = ""

    def load_image(self):
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            raise FileNotFoundError("Image could not be loaded. Check the file path.")
        return self.original_image

    def preprocess_image(self):
        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        self.filtered_image = cv2.bilateralFilter(self.gray_image, 11, 120, 120)
        self.edges = cv2.Canny(self.filtered_image, 50, 300)
        return self.edges

    def find_plate_contour(self):
        contours, hierarchy = cv2.findContours(self.edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = imutils.grab_contours((contours, hierarchy))
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

        for contour in contours:
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            if len(approx) == 4:
                self.plate_contour = approx.astype(np.int32)
                return self.plate_contour

        return None

    def create_mask(self):
        self.mask = np.zeros(self.gray_image.shape, np.uint8)
        if self.plate_contour is not None:
            cv2.drawContours(self.mask, [self.plate_contour], 0, (255, 255, 255), -1)
        return self.mask

    def extract_plate_region(self):
        coords = np.where(self.mask == 255)
        if len(coords[0]) == 0:
            return None

        (min_y, min_x) = (np.min(coords[0]), np.min(coords[1]))
        (max_y, max_x) = (np.max(coords[0]), np.max(coords[1]))

        self.cropped_plate = self.gray_image[min_y:max_y + 1, min_x:max_x + 1]
        return self.cropped_plate

    def enhance_plate_for_ocr(self):
        if self.cropped_plate is None:
            return None

        resized = cv2.resize(self.cropped_plate, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(resized, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 2
        )

        kernel = np.ones((3, 3), np.uint8)
        morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        return morph

    def recognize_text(self, processed_plate):
        if processed_plate is None:
            return ""

        custom_config = r"-l tr --oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        text = pytesseract.image_to_string(processed_plate, config=custom_config)
        self.recognized_text = text.strip()
        return self.recognized_text

    def save_results(self, processed_plate):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        cv2.imwrite(os.path.join(self.output_dir, f"{timestamp}_original.jpg"), self.original_image)
        cv2.imwrite(os.path.join(self.output_dir, f"{timestamp}_edges.jpg"), self.edges)
        cv2.imwrite(os.path.join(self.output_dir, f"{timestamp}_mask.jpg"), self.mask)
        if self.cropped_plate is not None:
            cv2.imwrite(os.path.join(self.output_dir, f"{timestamp}_cropped_plate.jpg"), self.cropped_plate)
        if processed_plate is not None:
            cv2.imwrite(os.path.join(self.output_dir, f"{timestamp}_processed_plate.jpg"), processed_plate)

        with open(os.path.join(self.output_dir, f"{timestamp}_plate.txt"), "w") as f:
            f.write(self.recognized_text)

    def display_steps(self, processed_plate):
        cv2.imshow("1 - Original Image", self.original_image)
        cv2.imshow("2 - Grayscale", self.gray_image)
        cv2.imshow("3 - Bilateral Filtered", self.filtered_image)
        cv2.imshow("4 - Edge Detection", self.edges)
        cv2.imshow("5 - Plate Mask", self.mask)
        if self.cropped_plate is not None:
            cv2.imshow("6 - Cropped Plate", self.cropped_plate)
        if processed_plate is not None:
            cv2.imshow("7 - Processed Plate for OCR", processed_plate)

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def run(self):
        self.load_image()
        self.preprocess_image()
        self.find_plate_contour()
        self.create_mask()
        self.extract_plate_region()
        processed_plate = self.enhance_plate_for_ocr()
        self.recognize_text(processed_plate)
        self.save_results(processed_plate)
        self.display_steps(processed_plate)
        print("Recognized License Plate:", self.recognized_text)


if __name__ == "__main__":
    image_path = "YourPlate.jpeg"
    recognizer = AdvancedLicensePlateRecognizer(image_path)
    recognizer.run()
