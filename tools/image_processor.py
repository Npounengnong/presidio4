"""
Image Processing Module for PII Redaction Pipeline
Handles OCR, coordinate extraction, and AI vision analysis
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import time


@dataclass
class TextRegion:
    """Represents detected text with coordinates and context"""
    text: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    context_type: Optional[str] = None  # "button", "form_field", "label", "data"
    should_redact: bool = False


@dataclass
class ImageAnalysisResult:
    """Results from image analysis"""
    text_regions: List[TextRegion]
    image_dimensions: Tuple[int, int]  # (width, height)
    processing_time: float
    ai_analysis: Optional[Dict] = None
    raw_ocr_result: Optional[Dict] = None  # Store raw PaddleX OCR result


class ImageProcessor:
    """
    Handles OCR and coordinate extraction from images
    Designed for screenshot/dashboard PII redaction
    """
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize ImageProcessor for redaction and visualization only.
        OCR is now handled by Tesseract in main_pipeline.py
        """
        # No OCR initialization needed - handled externally with Tesseract
        # This class is now only for image manipulation (redaction + debug viz)
        pass
    
    def process_image(self, image_path: str) -> ImageAnalysisResult:
        """
        Process image and extract text with coordinates
        Returns structured data about text regions
        """
        start_time = time.time()
        
        print(f"📸 Processing image: {image_path}")
        
        # Load image
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            height, width = image.shape[:2]
            print(f"   📏 Image dimensions: {width}x{height}")
            
        except Exception as e:
            raise ValueError(f"Error loading image: {e}")
        
        # Run OCR with PaddleOCR 3.x API ONLY
        print(f"   🔍 Using PaddleOCR 3.x predict() method...")
        
        # Try different predict() formats
        try:
            # Format 1: predict(input=path)
            ocr_results = self.ocr.predict(input=image_path)
            print(f"   ✅ predict(input=) succeeded")
        except Exception as e1:
            try:
                # Format 2: predict(path)
                print(f"   🔄 predict(input=) failed: {e1}")
                print(f"   🔄 Trying predict(path)...")
                ocr_results = self.ocr.predict(image_path)
                print(f"   ✅ predict(path) succeeded")
            except Exception as e2:
                print(f"   ❌ Both predict() formats failed:")
                print(f"      predict(input=): {e1}")
                print(f"      predict(path): {e2}")
                raise ValueError(f"PaddleOCR 3.x predict() failed with both formats")
        
        # Debug: Print the actual OCR result structure
        print(f"   🔍 OCR result type: {type(ocr_results)}")
        if hasattr(ocr_results, '__len__'):
            print(f"   🔍 OCR result length: {len(ocr_results)}")
            
        # Let's see what we actually got
        if ocr_results and len(ocr_results) > 0:
            first_result = ocr_results[0]
            print(f"   🔍 First result type: {type(first_result)}")
            if hasattr(first_result, '__len__'):
                print(f"   🔍 First result length: {len(first_result)}")
            print(f"   🔍 First result sample: {str(first_result)[:200]}...")
        else:
            print("   🔍 OCR results are empty or None")
        
        # Store raw OCR result for refined hybrid analysis
        raw_ocr_dict = None
        if ocr_results and len(ocr_results) > 0:
            ocr_result_obj = ocr_results[0]
            if hasattr(ocr_result_obj, 'json'):
                raw_ocr_dict = ocr_result_obj.json
        
        # Convert OCR results to TextRegion objects
        text_regions = self._parse_ocr_results(ocr_results)
        
        processing_time = time.time() - start_time
        
        result = ImageAnalysisResult(
            text_regions=text_regions,
            image_dimensions=(width, height),
            processing_time=processing_time,
            raw_ocr_result=raw_ocr_dict
        )
        
        print(f"   ⚡ Processing completed in {processing_time:.2f}s")
        return result
    
    def _parse_ocr_results(self, ocr_results) -> List[TextRegion]:
        """Convert PaddleOCR 3.x results to TextRegion objects"""
        text_regions = []
        
        print(f"   🔍 Parsing PaddleOCR 3.x results...")
        
        try:
            # PaddleOCR 3.x returns result objects with methods
            if hasattr(ocr_results, '__iter__') and len(ocr_results) > 0:
                for i, result_obj in enumerate(ocr_results):
                    print(f"   🔍 Processing result object {i}: {type(result_obj)}")
                    
                    # Check if it's a result object with methods
                    if hasattr(result_obj, '__dict__'):
                        print(f"   🔍 Result object attributes: {list(result_obj.__dict__.keys())}")
                    
                    # Try to extract text regions from the result object
                    # The exact method may vary based on PaddleOCR 3.x implementation
                    regions = self._extract_text_from_result(result_obj)
                    text_regions.extend(regions)
            else:
                print(f"   ⚠️  OCR results are empty or not iterable")
            
        except Exception as e:
            print(f"   ⚠️  Error parsing PaddleOCR 3.x results: {e}")
            import traceback
            traceback.print_exc()
            
        print(f"   🎯 Extracted {len(text_regions)} text regions from PaddleOCR 3.x")
        return text_regions
    
    def _extract_text_from_result(self, result_obj) -> List[TextRegion]:
        """Extract text regions from a PaddleOCR 3.x result object"""
        regions = []
        
        try:
            # Force OCRResult parsing since we can see rec_texts in the keys
            print(f"   🔧 Forcing OCRResult parsing...")
            regions = self._parse_ocr_result_format(result_obj)
                
        except Exception as e:
            print(f"   ⚠️  Error extracting from result object: {e}")
            
        return regions
    
    def _parse_text_data(self, text_data) -> List[TextRegion]:
        """Parse extracted text data into TextRegion objects"""
        regions = []
        
        try:
            if isinstance(text_data, (list, tuple)):
                for item in text_data:
                    if isinstance(item, dict):
                        # Dict format: {'text': 'text', 'bbox': [...], 'confidence': 0.9}
                        text = item.get('text', '')
                        bbox_data = item.get('bbox', [])
                        confidence = item.get('confidence', 1.0)
                        
                        if text and bbox_data:
                            bbox = self._convert_bbox(bbox_data)
                            context_type = self._classify_text_context(text, bbox)
                            
                            region = TextRegion(
                                text=text,
                                bbox=bbox,
                                confidence=confidence,
                                context_type=context_type
                            )
                            regions.append(region)
                            print(f"   ✅ Parsed: '{text}' (conf: {confidence:.2f})")
                            
        except Exception as e:
            print(f"   ⚠️  Error parsing text data: {e}")
            
        return regions
    
    def _parse_ocr_result_format(self, result_obj) -> List[TextRegion]:
        """Parse PaddleOCR 3.x OCRResult object format"""
        regions = []
        
        try:
            # Extract the key components from OCRResult
            rec_texts = result_obj.get('rec_texts', [])
            rec_scores = result_obj.get('rec_scores', [])
            rec_boxes = result_obj.get('rec_boxes', [])
            rec_polys = result_obj.get('rec_polys', [])
            
            print(f"   🔍 rec_texts: {len(rec_texts)} items")
            print(f"   🔍 rec_scores: {len(rec_scores)} items") 
            print(f"   🔍 rec_boxes: {len(rec_boxes)} items")
            print(f"   🔍 rec_polys: {len(rec_polys)} items")
            
            # Use whichever bbox format is available (handle numpy arrays)
            bboxes = rec_boxes if len(rec_boxes) > 0 else rec_polys
            
            if len(rec_texts) > 0 and len(rec_scores) > 0 and len(bboxes) > 0:
                print(f"   ✅ Processing {len(rec_texts)} recognized texts...")
                
                for i, (text, score, bbox) in enumerate(zip(rec_texts, rec_scores, bboxes)):
                    try:
                        if text and text.strip():  # Only process non-empty text
                            # Use PaddleOCR coordinates directly - they're (4,2) numpy arrays
                            try:
                                # PaddleOCR 3.x format: bbox is numpy array shape (4,2) with 4 corner points
                                import numpy as np
                                if isinstance(bbox, np.ndarray) and bbox.shape == (4, 2):
                                    # Get bounding rectangle from 4 corner points
                                    x_coords = bbox[:, 0]
                                    y_coords = bbox[:, 1]
                                    x1, x2 = int(np.min(x_coords)), int(np.max(x_coords))
                                    y1, y2 = int(np.min(y_coords)), int(np.max(y_coords))
                                    converted_bbox = (x1, y1, x2, y2)
                                else:
                                    # Fallback for other formats
                                    converted_bbox = self._convert_bbox(bbox)
                                
                                # Use YAML patterns for initial PII detection
                                initial_policy = self._detect_pii_with_patterns(text)
                                
                                # Store initial decision (will be sent to Groq for validation later)
                                context_type = f"INITIAL_{initial_policy}"
                                
                                region = TextRegion(
                                    text=text,
                                    bbox=converted_bbox,
                                    confidence=float(score),
                                    context_type=context_type
                                )
                                
                                regions.append(region)
                                print(f"   ✅ Parsed: '{text}' (conf: {score:.2f})")
                            except Exception as bbox_error:
                                print(f"   ⚠️  Bbox processing failed for '{text}': {bbox_error}")
                                print(f"   🔍 Bbox type: {type(bbox)}, shape: {getattr(bbox, 'shape', 'N/A')}")
                        else:
                            print(f"   ⚠️  Empty text at index {i}")
                            
                    except Exception as e:
                        print(f"   ⚠️  Error processing text {i}: {e}")
                        continue
            else:
                print(f"   ⚠️  Missing required OCR data components")
                print(f"      rec_texts: {bool(rec_texts)}")
                print(f"      rec_scores: {bool(rec_scores)}")
                print(f"      bboxes: {bool(bboxes)}")
                
                # Debug: Show samples of what we have
                if rec_texts:
                    print(f"   🔍 Sample rec_texts: {rec_texts[:3]}")
                if rec_scores:
                    print(f"   🔍 Sample rec_scores: {rec_scores[:3]}")
                if bboxes:
                    print(f"   🔍 Sample bboxes: {bboxes[:3]}")
                
        except Exception as e:
            print(f"   ⚠️  Error parsing OCRResult format: {e}")
            import traceback
            traceback.print_exc()
            
        return regions
    
    def _parse_raw_ocr_data(self, raw_data) -> List[TextRegion]:
        """Parse raw OCR data as fallback"""
        regions = []
        
        try:
            # This is a fallback for unknown formats
            print(f"   🔍 Raw data type: {type(raw_data)}")
            print(f"   🔍 Raw data sample: {str(raw_data)[:200]}...")
            
            # Add specific parsing logic based on what we discover
            # For now, return empty to avoid errors
            
        except Exception as e:
            print(f"   ⚠️  Error parsing raw data: {e}")
            
        return regions
    
    def _convert_bbox(self, bbox_data) -> Tuple[int, int, int, int]:
        """Convert various bbox formats to (x1, y1, x2, y2)"""
        try:
            # Convert numpy arrays to lists first
            import numpy as np
            if isinstance(bbox_data, np.ndarray):
                bbox_data = bbox_data.tolist()
            
            # Handle different bbox formats
            if isinstance(bbox_data, (list, tuple)):
                # Check if it's already [x1, y1, x2, y2] format
                if len(bbox_data) == 4:
                    return tuple(map(int, bbox_data))
                # Check if it's point format [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                elif len(bbox_data) > 4 and isinstance(bbox_data[0], (list, tuple)):
                    return self._points_to_bbox(bbox_data)
                # If it's a flattened array [x1, y1, x2, y2, ...] take first 4
                elif len(bbox_data) >= 4:
                    return tuple(map(int, bbox_data[:4]))
                    
        except Exception as e:
            print(f"   ⚠️  Error converting bbox: {e}")
            print(f"   🔍 Bbox data type: {type(bbox_data)}")
            print(f"   🔍 Bbox data: {bbox_data}")
            
        return (0, 0, 10, 10)  # Default bbox if conversion fails
    
    def _load_yaml_patterns(self, patterns_file: str) -> List[Dict]:
        """Load PII detection patterns from YAML file"""
        patterns_path = Path(patterns_file)
        
        if not patterns_path.exists():
            raise FileNotFoundError(f"Patterns file not found: {patterns_file}")
        
        with open(patterns_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        patterns = []
        patterns_data = data.get('patterns', {})
        
        for pattern_id, pattern_info in patterns_data.items():
            try:
                # Compile the regex pattern
                pattern_regex = pattern_info.get('pattern', '')
                compiled_pattern = re.compile(pattern_regex, re.IGNORECASE | re.MULTILINE)
                
                pattern_entry = {
                    'id': pattern_id,
                    'type': pattern_info.get('type', 'unknown'),
                    'pattern': compiled_pattern,
                    'confidence': pattern_info.get('confidence', 0.5)
                }
                
                patterns.append(pattern_entry)
                
            except re.error:
                # Skip invalid regex patterns
                continue
        
        return patterns
    
    def _detect_pii_with_patterns(self, text: str) -> str:
        """
        Detect PII using YAML patterns and return initial policy decision
        Returns: POP1 (preserve), POP2 (mask), POP3 (encrypt)
        """
        if not text or not text.strip():
            return "POP1"
        
        highest_confidence = 0
        best_match_type = None
        
        # Run patterns against the text
        for pattern_entry in self.patterns:
            try:
                matches = pattern_entry['pattern'].finditer(text)
                
                for match in matches:
                    if pattern_entry['confidence'] > highest_confidence:
                        highest_confidence = pattern_entry['confidence']
                        best_match_type = pattern_entry['type']
                        
            except Exception:
                continue
        
        if best_match_type:
            # Map PII types to policies based on sensitivity
            if best_match_type in ['ssn', 'credit_card', 'bank_account', 'passport']:
                return "POP3"  # High sensitivity - encrypt
            elif best_match_type in ['email', 'phone', 'address']:
                return "POP2"  # Medium sensitivity - mask
            else:
                return "POP2"  # Default for detected PII - mask
        else:
            # No PII detected - check if it's business context
            business_indicators = ['dashboard', 'button', 'label', 'menu', 'title']
            text_lower = text.lower()
            
            if any(indicator in text_lower for indicator in business_indicators):
                return "POP1"  # Business context - preserve
            else:
                return "POP1"  # Default - preserve
    
    def _parse_new_format(self, ocr_results) -> List[TextRegion]:
        """Parse PaddleOCR 3.x format"""
        text_regions = []
        
        try:
            for result in ocr_results:
                # The new format structure - need to inspect actual results
                # This is a placeholder that may need adjustment based on actual output
                if hasattr(result, 'text_regions'):
                    for region_data in result.text_regions:
                        text = region_data.get('text', '')
                        confidence = region_data.get('confidence', 0.0)
                        bbox_points = region_data.get('bbox', [])
                        
                        if text and bbox_points:
                            bbox = self._points_to_bbox(bbox_points)
                            context_type = self._classify_text_context(text, bbox)
                            
                            region = TextRegion(
                                text=text,
                                bbox=bbox,
                                confidence=confidence,
                                context_type=context_type
                            )
                            text_regions.append(region)
                            
        except Exception as e:
            print(f"⚠️  Error parsing new format: {e}")
            
        return text_regions
    
    def _parse_legacy_format(self, ocr_results) -> List[TextRegion]:
        """Parse legacy PaddleOCR format with better error handling"""
        text_regions = []
        
        if not ocr_results or not ocr_results[0]:
            print("   🔍 No OCR results to parse")
            return text_regions
        
        print(f"   🔍 Parsing {len(ocr_results[0])} OCR items...")
        
        for i, item in enumerate(ocr_results[0]):
            try:
                # Debug: Show what we're trying to parse
                print(f"   🔍 Item {i}: {type(item)} - {str(item)[:100]}...")
                
                # Handle different possible formats
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    bbox_points = item[0]
                    text_info = item[1]
                    
                    # Extract text and confidence
                    if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                        text = str(text_info[0])
                        confidence = float(text_info[1])
                    elif isinstance(text_info, str):
                        text = text_info
                        confidence = 1.0
                    else:
                        print(f"   ⚠️  Unexpected text_info format: {type(text_info)}")
                        continue
                    
                    # Convert bbox points to rectangle coordinates
                    if bbox_points and len(bbox_points) >= 4:
                        bbox = self._points_to_bbox(bbox_points)
                        
                        # Initial context classification
                        context_type = self._classify_text_context(text, bbox)
                        
                        region = TextRegion(
                            text=text,
                            bbox=bbox,
                            confidence=confidence,
                            context_type=context_type
                        )
                        
                        text_regions.append(region)
                        print(f"   ✅ Parsed: '{text}' (conf: {confidence:.2f})")
                    else:
                        print(f"   ⚠️  Invalid bbox_points: {bbox_points}")
                        
                else:
                    print(f"   ⚠️  Unexpected item format: {type(item)}")
                    
            except Exception as e:
                print(f"   ⚠️  Error parsing item {i}: {e}")
                print(f"   🔍 Item details: {str(item)}")
                continue
        
        print(f"   🎯 Successfully parsed {len(text_regions)} text regions")
        return text_regions
    
    def _points_to_bbox(self, points) -> Tuple[int, int, int, int]:
        """Convert OCR bbox points to (x1, y1, x2, y2) format"""
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))
        
        return (x1, y1, x2, y2)
    
    def _classify_text_context(self, text: str, bbox: Tuple[int, int, int, int]) -> str:
        """
        Initial context classification based on text characteristics
        Will be enhanced by AI vision analysis
        """
        text_lower = text.lower().strip()
        
        # Button-like text (short, action words)
        button_patterns = ['login', 'submit', 'save', 'cancel', 'ok', 'delete', 'edit', 'create', 'update']
        if any(pattern in text_lower for pattern in button_patterns) and len(text) < 20:
            return "button"
        
        # Form labels (ends with : or common label patterns)
        if text.endswith(':') or any(label in text_lower for label in ['name', 'email', 'address', 'phone']):
            return "form_label"
        
        # Navigation/menu items
        nav_patterns = ['dashboard', 'settings', 'profile', 'home', 'menu', 'nav']
        if any(pattern in text_lower for pattern in nav_patterns):
            return "navigation"
        
        # Potential data values (numbers, emails, etc.)
        if any(char.isdigit() for char in text) and len(text) > 3:
            return "potential_data"
        
        return "text"
    
    def debug_redaction_boxes(self, image_path: str, redaction_regions: List[Tuple[int, int, int, int]], 
                             output_path: str) -> bool:
        """
        Create a debug visualization showing exact redaction box coordinates
        """
        try:
            from PIL import ImageDraw, ImageFont
            
            image = Image.open(image_path)
            draw = ImageDraw.Draw(image)
            
            print(f"📊 Creating debug visualization with {len(redaction_regions)} boxes...")
            
            for i, (x1, y1, x2, y2) in enumerate(redaction_regions):
                # Draw red rectangle
                draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
                
                # Draw coordinates label
                label = f"#{i+1}: ({x1},{y1})-({x2},{y2})"
                draw.text((x1, max(0, y1-15)), label, fill='red')
                
                print(f"   📍 Box {i+1}: ({x1},{y1}) → ({x2},{y2}) | Size: {x2-x1}x{y2-y1}")
            
            image.save(output_path)
            print(f"✅ Debug visualization saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error creating debug visualization: {e}")
            return False
    
    def debug_redaction_quads(self, image_path: str, quads, output_path: str) -> bool:
        """
        Draw original OCR quadrilaterals (4-point polygons) on the same cv2 canvas
        to verify alignment without AABB drift.
        """
        try:
            import cv2
            import numpy as np

            img = cv2.imread(image_path)
            if img is None:
                print(f"❌ Could not load image for quad debug: {image_path}")
                return False

            print(f"📊 Drawing {len(quads)} quads with cv2.polylines...")
            for i, quad in enumerate(quads):
                try:
                    # Round at the end only, convert to int32 for cv2
                    poly = np.rint(np.array(quad, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(img, [poly], isClosed=True, color=(0, 0, 255), thickness=2)
                except Exception as e:
                    if i < 10:
                        print(f"   ⚠️ Skip quad {i}: {e}")

            cv2.imwrite(output_path, img)
            print(f"✅ Quad debug saved: {output_path}")
            return True
        except Exception as e:
            print(f"❌ Error creating quad debug: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _expand_quad(self, quad, pad_px=3):
        """Expand a 4x2 quad outward by pad_px (affine-free quick approx)."""
        q = np.array(quad, dtype=np.float32)
        cx, cy = q[:,0].mean(), q[:,1].mean()
        v = q - np.array([[cx, cy]])
        n = np.sqrt((v**2).sum(axis=1, keepdims=True)) + 1e-6
        v = v / n
        return (q + v * pad_px).astype(np.float32)
    
    def redact_quads_smart(self, image_path: str, quads: List, output_path: str,
                           pad_px=3, merge_kernel=3, mode="black") -> bool:
        """
        Redact using the original OCR quadrilaterals (no AABB drift).
        
        Args:
            image_path: Input image path
            quads: List of 4x2 quadrilaterals from OCR
            output_path: Output image path
            pad_px: Grow each quad slightly so no pixels leak
            merge_kernel: Morphological closing size to fuse tiny gaps
            mode: "black" | "blur" | ("sample", radius_px)
        """
        try:
            img_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError(f"Could not read image: {image_path}")
            h, w = img_bgr.shape[:2]
            
            print(f"🎨 Smart quad redaction: {len(quads)} regions...")
            print(f"   📐 Image: {w}x{h}, pad: {pad_px}px, merge: {merge_kernel}px")
            
            # 1) Build a binary mask from expanded quads
            mask = np.zeros((h, w), dtype=np.uint8)
            for i, q in enumerate(quads):
                try:
                    q_exp = self._expand_quad(q, pad_px=pad_px)
                    poly = np.rint(q_exp).astype(np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(mask, [poly], 255)
                except Exception as e:
                    if i < 3:
                        print(f"   ⚠️  Failed to expand quad {i+1}: {e}")
                    continue
            
            # 2) Merge adjacent regions to avoid pinholes
            if merge_kernel and merge_kernel > 1:
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (merge_kernel, merge_kernel))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
                print(f"   ✅ Morphological closing applied ({merge_kernel}x{merge_kernel})")
            
            # 3) Apply redaction
            if mode == "black":
                redacted = img_bgr.copy()
                redacted[mask == 255] = (0, 0, 0)
                print(f"   ✅ Black fill applied")
            
            elif mode == "blur":
                blur_ksize = 21
                blurred = cv2.GaussianBlur(img_bgr, (blur_ksize | 1, blur_ksize | 1), 0)
                redacted = np.where(mask[..., None] == 255, blurred, img_bgr)
                print(f"   ✅ Blur applied (ksize={blur_ksize})")
            
            elif isinstance(mode, tuple) and mode[0] == "sample":
                radius = int(mode[1])
                redacted = img_bgr.copy()
                num_labels, labels = cv2.connectedComponents(mask, connectivity=8)
                for lab in range(1, num_labels):
                    region = (labels == lab)
                    rim = cv2.dilate(region.astype(np.uint8), 
                                   np.ones((radius*2+1, radius*2+1), np.uint8), 1) ^ region
                    ys, xs = np.where(rim)
                    if len(xs) == 0:
                        fill = (0, 0, 0)
                    else:
                        fill = tuple(np.median(img_bgr[ys, xs], axis=0).astype(np.uint8).tolist())
                    redacted[region] = fill
                print(f"   ✅ Background sampling applied (radius={radius})")
            else:
                raise ValueError(f"Unknown mode: {mode}")
            
            cv2.imwrite(output_path, redacted)
            print(f"✅ Smart redacted image saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error in smart quad redaction: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def redact_image(self, image_path: str, redaction_regions: List[Tuple[int, int, int, int]], 
                     output_path: str) -> bool:
        """
        SIMPLE DIRECT REDACTION: Fill exact bounding boxes with background color
        Preserves original image format and color mode
        """
        try:
            # Load image with PIL and preserve mode
            image = Image.open(image_path)
            original_mode = image.mode
            
            # Convert to RGB if needed for consistent processing
            if image.mode not in ('RGB', 'RGBA'):
                image = image.convert('RGB')
            
            img_array = np.array(image).copy()
            img_height, img_width = img_array.shape[:2]
            
            if not redaction_regions:
                print(f"   ⚠️  No redaction regions provided!")
                # Still save the image unchanged
                image.save(output_path, quality=95)
                return True
            
            print(f"🎨 Applying {len(redaction_regions)} redactions...")
            print(f"   📐 Image: {img_width}x{img_height}, mode: {original_mode} → {image.mode}")
            
            # Process each region with direct fill
            redacted_count = 0
            for i, region in enumerate(redaction_regions):
                try:
                    # Unpack coordinates
                    x1, y1, x2, y2 = region
                    
                    # Validate coordinates
                    if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0:
                        print(f"   ⚠️  Skipped region {i+1}: Invalid coordinates ({x1},{y1},{x2},{y2})")
                        continue
                    
                    # Clip to image bounds
                    x1 = max(0, min(x1, img_width))
                    y1 = max(0, min(y1, img_height))
                    x2 = max(0, min(x2, img_width))
                    y2 = max(0, min(y2, img_height))
                    
                    # Use SOLID BLACK for redaction - clear and obvious
                    bg_color = (0, 0, 0)  # Black - unmistakable redaction
                    
                    # VERIFY region before fill
                    before_sample = img_array[y1, x1].copy() if y1 < img_array.shape[0] and x1 < img_array.shape[1] else None
                    
                    # Fill the region
                    img_array[y1:y2, x1:x2] = bg_color
                    redacted_count += 1
                    
                    # VERIFY region after fill  
                    after_sample = img_array[y1, x1].copy() if y1 < img_array.shape[0] and x1 < img_array.shape[1] else None
                    
                    if i < 3:  # Print first 3 with full verification
                        print(f"   ✅ Region {i+1}: ({x1},{y1})→({x2},{y2})")
                        print(f"      Before: {before_sample}, After: {after_sample}, Target: {bg_color}")
                        print(f"      Changed: {not np.array_equal(before_sample, after_sample) if before_sample is not None else 'N/A'}")
                        
                except Exception as e:
                    print(f"   ❌ Failed to redact region {i+1}: {e}")
            
            if len(redaction_regions) > 5:
                print(f"   ✅ ... and {len(redaction_regions) - 5} more regions")
            
            # Convert back to PIL with correct mode and save
            result_image = Image.fromarray(img_array, mode='RGB')
            result_image.save(output_path, quality=95)
            print(f"✅ Redacted image saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error redacting image: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def visualize_text_regions(self, image_path: str, analysis_result: ImageAnalysisResult, 
                              output_path: str) -> bool:
        """
        Create visualization showing detected text regions with color coding
        """
        try:
            image = Image.open(image_path)
            draw = ImageDraw.Draw(image)
            
            color_map = {
                'button': 'green',
                'form_label': 'blue', 
                'navigation': 'purple',
                'potential_data': 'red',
                'text': 'gray'
            }
            
            for region in analysis_result.text_regions:
                color = color_map.get(region.context_type, 'gray')
                x1, y1, x2, y2 = region.bbox
                
                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                
                # Add label
                draw.text((x1, y1-15), f"{region.context_type}", fill=color)
            
            image.save(output_path)
            print(f"📊 Text region visualization saved: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error creating visualization: {e}")
            return False


if __name__ == "__main__":
    # Test the image processor
    processor = ImageProcessor()
    
    # Test with passport image
    test_image = "data/passport.jpg"
    result = processor.process_image(test_image)
    
    print(f"\n📊 Analysis Results:")
    print(f"   🔍 Found {len(result.text_regions)} text regions")
    
    for i, region in enumerate(result.text_regions, 1):
        print(f"   {i}. '{region.text}' ({region.context_type}) - conf: {region.confidence:.2f}")
