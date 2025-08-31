#!/usr/bin/env python3
"""
Receipt Image Preprocessor for Tesseract OCR
Applies various image processing techniques to improve OCR accuracy on receipt images.
"""

import cv2
import numpy as np
from PIL import Image
import argparse
import os
from typing import Tuple, Optional
import pytesseract


class ReceiptPreprocessor:
    """Preprocesses receipt images for optimal Tesseract OCR results."""
    
    def __init__(self, target_dpi: int = 300):
        """
        Initialize the preprocessor.
        
        Args:
            target_dpi: Target DPI for image rescaling (Tesseract works best at 300+ DPI)
        """
        self.target_dpi = target_dpi
    
    def load_image(self, image_path: str) -> np.ndarray:
        """Load image from file path."""
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        return image
    
    def remove_alpha_channel(self, image: np.ndarray) -> np.ndarray:
        """
        Remove alpha channel by blending with white background.
        This is important as Tesseract may have issues with transparency.
        """
        if image.shape[2] == 4:  # RGBA
            # Create white background
            white_bg = np.ones_like(image[:, :, :3]) * 255
            
            # Extract alpha channel and normalize
            alpha = image[:, :, 3] / 255.0
            alpha = np.stack([alpha] * 3, axis=2)
            
            # Blend image with white background
            image = (alpha * image[:, :, :3] + (1 - alpha) * white_bg).astype(np.uint8)
        
        return image
    
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale."""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    def estimate_dpi(self, image: np.ndarray, assumed_char_height_mm: float = 3.0) -> int:
        """
        Estimate DPI based on average character height.
        Assumes typical receipt character height of ~3mm.
        """
        # Use simple edge detection to find text regions
        edges = cv2.Canny(image, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 150  # Default fallback
        
        # Get average height of small contours (likely characters)
        heights = []
        for contour in contours:
            _, _, _, h = cv2.boundingRect(contour)
            if 5 < h < 100:  # Filter reasonable character sizes
                heights.append(h)
        
        if not heights:
            return 150
        
        avg_height_px = np.median(heights)
        # DPI = (height_in_pixels * 25.4) / height_in_mm
        estimated_dpi = int((avg_height_px * 25.4) / assumed_char_height_mm)
        
        return max(150, min(600, estimated_dpi))  # Clamp to reasonable range
    
    def rescale_image(self, image: np.ndarray, current_dpi: Optional[int] = None) -> np.ndarray:
        """
        Rescale image to target DPI for optimal OCR.
        Tesseract works best with 300+ DPI.
        """
        if current_dpi is None:
            current_dpi = self.estimate_dpi(image)
        
        if current_dpi < self.target_dpi:
            scale_factor = self.target_dpi / current_dpi
            new_width = int(image.shape[1] * scale_factor)
            new_height = int(image.shape[0] * scale_factor)
            
            # Use INTER_CUBIC for upscaling
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        return image
    
    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise from the image using various techniques.
        """
        # Apply bilateral filter to reduce noise while keeping edges sharp
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        # Apply morphological opening to remove small noise
        kernel = np.ones((2, 2), np.uint8)
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
        
        return denoised
    
    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization).
        """
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(image)
    
    def binarize(self, image: np.ndarray, method: str = 'otsu') -> np.ndarray:
        """
        Convert image to binary (black and white).
        
        Args:
            method: Binarization method ('otsu', 'adaptive', 'sauvola')
        """
        if method == 'otsu':
            # Otsu's thresholding
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        elif method == 'adaptive':
            # Adaptive thresholding
            binary = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY, 11, 2
            )
        
        elif method == 'sauvola':
            # Sauvola thresholding (requires scikit-image)
            try:
                from skimage.filters import threshold_sauvola
                thresh_sauvola = threshold_sauvola(image, window_size=25)
                binary = ((image > thresh_sauvola) * 255).astype(np.uint8)
            except ImportError:
                print("Warning: scikit-image not installed, falling back to Otsu")
                _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        else:
            raise ValueError(f"Unknown binarization method: {method}")
        
        return binary
    
    def invert_if_needed(self, image: np.ndarray) -> np.ndarray:
        """
        Invert image if it has dark background and light text.
        Tesseract 4.x works better with dark text on light background.
        """
        # Calculate mean intensity
        mean_intensity = np.mean(image)
        
        # If image is mostly dark (likely inverted), invert it
        if mean_intensity < 127:
            return cv2.bitwise_not(image)
        
        return image
    
    def deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Correct image skew/rotation.
        """
        # Find all text regions
        coords = np.column_stack(np.where(image > 0))
        
        if len(coords) > 100:  # Need enough points
            # Find minimum area rectangle
            angle = cv2.minAreaRect(coords)[-1]
            
            # Adjust angle
            if angle < -45:
                angle = 90 + angle
            elif angle > 45:
                angle = angle - 90
            
            # Rotate image
            if abs(angle) > 0.5:  # Only rotate if skew is significant
                (h, w) = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(
                    image, M, (w, h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
        
        return image
    
    def add_border(self, image: np.ndarray, border_size: int = 10) -> np.ndarray:
        """
        Add white border around the image.
        This helps Tesseract with text near edges.
        """
        return cv2.copyMakeBorder(
            image, border_size, border_size, border_size, border_size,
            cv2.BORDER_CONSTANT, value=255
        )
    
    def remove_shadows(self, image: np.ndarray) -> np.ndarray:
        """
        Remove shadows from scanned receipts using morphological operations.
        """
        # Dilate to remove text
        dilated = cv2.dilate(image, np.ones((7, 7), np.uint8))
        
        # Median blur to get background
        bg = cv2.medianBlur(dilated, 21)
        
        # Calculate difference and normalize
        diff = 255 - cv2.absdiff(image, bg)
        norm = cv2.normalize(diff, None, alpha=0, beta=255, 
                           norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
        
        return norm
    
    def process_receipt(self, image_path: str, output_path: Optional[str] = None,
                       binarization_method: str = 'otsu',
                       remove_shadows_flag: bool = True) -> np.ndarray:
        """
        Apply full preprocessing pipeline to a receipt image.
        
        Args:
            image_path: Path to input image
            output_path: Optional path to save processed image
            binarization_method: Method for binarization ('otsu', 'adaptive', 'sauvola')
            remove_shadows_flag: Whether to apply shadow removal
        
        Returns:
            Processed image as numpy array
        """
        # Load image
        image = self.load_image(image_path)
        
        # Remove alpha channel if present
        image = self.remove_alpha_channel(image)
        
        # Convert to grayscale
        image = self.convert_to_grayscale(image)
        
        # Rescale to optimal DPI
        image = self.rescale_image(image)
        
        # Denoise
        image = self.denoise(image)
        
        # Remove shadows if requested
        if remove_shadows_flag:
            image = self.remove_shadows(image)
        
        # Enhance contrast
        image = self.enhance_contrast(image)
        
        # Binarize
        image = self.binarize(image, method=binarization_method)
        
        # Invert if needed (ensure dark text on light background)
        image = self.invert_if_needed(image)
        
        # Deskew
        image = self.deskew(image)
        
        # Add border
        image = self.add_border(image)
        
        # Save if output path provided
        if output_path:
            cv2.imwrite(output_path, image)
            print(f"Processed image saved to: {output_path}")
        
        return image


def main():
    """Main function to handle command line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess receipt images for optimal Tesseract OCR results"
    )
    parser.add_argument("input", help="Path to input receipt image")
    parser.add_argument("-o", "--output", help="Path to save processed image")
    parser.add_argument("--dpi", type=int, default=300, 
                       help="Target DPI for rescaling (default: 300)")
    parser.add_argument("--binarization", choices=['otsu', 'adaptive', 'sauvola'],
                       default='otsu', help="Binarization method (default: otsu)")
    parser.add_argument("--no-shadow-removal", action="store_true",
                       help="Disable shadow removal")
    parser.add_argument("--show", action="store_true",
                       help="Display before and after images")
    parser.add_argument("--ocr", action="store_true",
                       help="Run OCR on processed image and display results")
    
    args = parser.parse_args()
    
    # Create preprocessor
    preprocessor = ReceiptPreprocessor(target_dpi=args.dpi)
    
    # Load original image for comparison
    original = cv2.imread(args.input)
    
    # Process image
    processed = preprocessor.process_receipt(
        args.input,
        args.output,
        binarization_method=args.binarization,
        remove_shadows_flag=not args.no_shadow_removal
    )
    
    # Show images if requested
    if args.show:
        # Convert original to grayscale for fair comparison
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        
        # Resize for display if too large
        max_height = 800
        if original_gray.shape[0] > max_height or processed.shape[0] > max_height:
            # Calculate scale factors
            scale_original = max_height / original_gray.shape[0]
            scale_processed = max_height / processed.shape[0]
            scale = min(scale_original, scale_processed)
            
            # Resize both images with the same scale
            new_width_original = int(original_gray.shape[1] * scale)
            new_height_original = int(original_gray.shape[0] * scale)
            new_width_processed = int(processed.shape[1] * scale)
            new_height_processed = int(processed.shape[0] * scale)
            
            original_gray = cv2.resize(original_gray, (new_width_original, new_height_original))
            processed_display = cv2.resize(processed, (new_width_processed, new_height_processed))
        else:
            processed_display = processed
        
        # Ensure both images have the same height for concatenation
        if original_gray.shape[0] != processed_display.shape[0]:
            target_height = max(original_gray.shape[0], processed_display.shape[0])
            
            # Pad the shorter image with white pixels
            if original_gray.shape[0] < target_height:
                pad_height = target_height - original_gray.shape[0]
                original_gray = cv2.copyMakeBorder(
                    original_gray, 0, pad_height, 0, 0, 
                    cv2.BORDER_CONSTANT, value=255
                )
            else:
                pad_height = target_height - processed_display.shape[0]
                processed_display = cv2.copyMakeBorder(
                    processed_display, 0, pad_height, 0, 0, 
                    cv2.BORDER_CONSTANT, value=255
                )
        
        # Add a separator line between images
        separator = np.full((original_gray.shape[0], 5), 128, dtype=np.uint8)
        
        # Show side by side
        combined = np.hstack([original_gray, separator, processed_display])
        # Add labels to the image
        cv2.putText(combined, "Original", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        cv2.putText(combined, "Processed", (original_gray.shape[1] + 15, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
        
        cv2.imshow("Original | Processed", combined)
        print("\nPress any key to close the image window...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    
    # Run OCR if requested
    if args.ocr:
        print("\nRunning OCR on processed image...")
        try:
            # Configure Tesseract
            custom_config = r'--oem 3 --psm 4'  # PSM 4: single column of variable sizes
            text = pytesseract.image_to_string(processed, config=custom_config)
            print("\nExtracted Text:")
            print("-" * 50)
            print(text)
            print("-" * 50)

            # Also get confidence scores
            data = pytesseract.image_to_data(processed, output_type=pytesseract.Output.DICT, config=custom_config)
            confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
            if confidences:
                avg_confidence = sum(confidences) / len(confidences)
                print(f"\nAverage OCR Confidence: {avg_confidence:.2f}%")
                print(f"Total words detected: {len(confidences)}")
                
        except Exception as e:
            print(f"OCR Error: {e}")
            print("Make sure Tesseract is installed and pytesseract is configured correctly")


if __name__ == "__main__":
    main()