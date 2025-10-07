"""
Main Image PII Redaction Pipeline
Streamlined image-to-image PII redaction for screenshots and dashboards
"""

import os
import json
import time
from pathlib import Path
from typing import List, Tuple, Optional
from dotenv import load_dotenv

from tools import ImageProcessor, AIVisionAnalyzer, apply_refined_hybrid_analysis


class ImagePIIRedactionPipeline:
    """
    Complete pipeline for image-based PII redaction
    Input: Screenshot/dashboard image
    Output: Same image with PII regions redacted
    """
    
    def __init__(self, use_ai_vision: bool = True, ai_provider: str = "groq"):
        """
        Initialize the pipeline
        
        Args:
            use_ai_vision: Whether to use AI vision analysis (vs local heuristics only)
            ai_provider: Preferred AI provider ("groq", "openai", "anthropic", "gemini")
        """
        print("🚀 Initializing Image PII Redaction Pipeline...")
        
        # Load environment variables
        load_dotenv()
        
        # Store configuration
        self.use_ai_vision = use_ai_vision
        
        # Initialize image processor (for redaction)
        from tools.image_processor import ImageProcessor
        self.image_processor = ImageProcessor()
        
        # Initialize AI analyzer if requested
        if use_ai_vision:
            from tools.ai_vision_analyzer import AIVisionAnalyzer
            from tools.pattern_learner import PatternLearner
            self.ai_analyzer = AIVisionAnalyzer()
            self.ai_provider = ai_provider
            self.pattern_learner = PatternLearner(storage_path="outputs/learned_patterns.json")
        else:
            self.ai_analyzer = None
            self.ai_provider = None
            self.pattern_learner = None
        
        print(f"   ✅ Pipeline ready (AI Vision: {'enabled' if use_ai_vision else 'disabled'})")
    
    def redact_image(self, input_path: str, output_dir: str = "outputs", 
                    create_visualization: bool = False) -> dict:
        """
        Complete image redaction pipeline
        
        Args:
            input_path: Path to input image
            output_dir: Directory for outputs (will create redacted.png + analysis.json)
            create_visualization: Whether to create debug visualization
            
        Returns:
            dict: Processing results and statistics
        """
        start_time = time.time()
        
        # Setup output paths
        input_file = Path(input_path)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Create output filenames
        base_name = input_file.stem
        redacted_image = output_path / f"{base_name}_redacted.png"
        analysis_json = output_path / f"{base_name}_analysis.json"
        
        print(f"\n🎯 Processing image: {input_file.name}")
        print(f"   📤 Outputs: {output_dir}/")
        
        try:
            # Step 1: OCR + Raw Result Extraction  
            print("📍 Step 1: OCR extraction with refined hybrid analysis...")
            
            # Use the refined hybrid analyzer directly instead of old image processor
            from tools.refined_hybrid_analyzer import RefinedHybridAnalyzer
            import pytesseract
            import cv2
            import numpy as np
            from PIL import Image as PILImage
            
            # Initialize analyzer
            if not hasattr(self, 'hybrid_analyzer'):
                self.hybrid_analyzer = RefinedHybridAnalyzer()
                print("   ✅ Tesseract OCR ready (pixel-perfect coordinates)")
            
            print(f"📸 Processing with Tesseract OCR: {Path(input_path).name}")
            
            # Load image with cv2 for consistent coordinate space
            img_cv2 = cv2.imread(input_path)
            if img_cv2 is None:
                return self._create_result_dict(input_path, str(redacted_image), 0, 0, 0, time.time() - start_time)
            
            h_cv2, w_cv2 = img_cv2.shape[:2]
            print(f"   📐 Image size: {w_cv2}x{h_cv2}")
            
            # HYBRID OCR: Tesseract for boxes (precise) + Tesseract with better config for text
            print(f"   🔧 Running Hybrid OCR (Tesseract boxes + optimized text recognition)...")
            
            all_ocr_results = []
            try:
                # Multi-pass: PSM 3 for general + PSM 11 for large isolated numbers
                
                # Pass 1: PSM 3 - Fully automatic (good for mixed content)
                config_psm3 = '--psm 3 --oem 3'
                ocr_data_psm3 = pytesseract.image_to_data(
                    img_cv2, 
                    output_type=pytesseract.Output.DICT, 
                    config=config_psm3
                )
                
                # Pass 2: PSM 11 - Sparse text (catches large isolated text like "19806")
                config_psm11 = '--psm 11 --oem 3'
                ocr_data_psm11 = pytesseract.image_to_data(
                    img_cv2,
                    output_type=pytesseract.Output.DICT,
                    config=config_psm11
                )
                
                # Combine both results
                all_ocr_results.append(('PSM3', ocr_data_psm3))
                all_ocr_results.append(('PSM11', ocr_data_psm11))
                
                print(f"   ✅ Multi-pass OCR complete (PSM 3 + PSM 11 for large text)")
            except Exception as e:
                print(f"   ❌ Tesseract OCR failed: {e}")
                print(f"   💡 Make sure Tesseract is installed: pip install pytesseract")
                print(f"   💡 And binary: https://github.com/tesseract-ocr/tesseract")
                return self._create_result_dict(input_path, str(redacted_image), 0, 0, 0, time.time() - start_time)
            
            # Extract and merge text regions from both PSM modes
            rec_texts = []
            rec_boxes = []
            rec_quads = []
            seen_regions = set()  # Deduplicate by (text, approx position)
            
            for psm_name, ocr_data in all_ocr_results:
                n_boxes = len(ocr_data['text'])
                added = 0
                
                for i in range(n_boxes):
                    text = ocr_data['text'][i].strip()
                    conf = int(ocr_data['conf'][i])
                    
                    # Skip empty text or very low confidence
                    if not text or conf < 10:
                        continue
                    
                    x, y, w, h = ocr_data['left'][i], ocr_data['top'][i], ocr_data['width'][i], ocr_data['height'][i]
                    x1, y1, x2, y2 = x, y, x + w, y + h
                    
                    # Clip to image bounds
                    x1 = max(0, min(x1, w_cv2))
                    y1 = max(0, min(y1, h_cv2))
                    x2 = max(0, min(x2, w_cv2))
                    y2 = max(0, min(y2, h_cv2))
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    # Deduplicate: check if similar text at similar position
                    region_key = (text.lower(), x1 // 10, y1 // 10)
                    if region_key in seen_regions:
                        continue
                    seen_regions.add(region_key)
                    
                    # Store as (text, confidence_normalized)
                    rec_texts.append((text, conf / 100.0))
                    rec_boxes.append([x1, y1, x2, y2])
                    quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                    rec_quads.append(quad)
                    added += 1
                
                print(f"   📊 {psm_name}: +{added} unique regions")
            
            print(f"   ✅ Total: {len(rec_texts)} text regions extracted")
            
            # Sample first box for debugging
            if rec_boxes and len(rec_boxes) > 0:
                sample_box = rec_boxes[0]
                sample_item = rec_texts[0] if rec_texts else ("", 1.0)
                sample_text = sample_item[0] if isinstance(sample_item, (list, tuple)) and len(sample_item) > 0 else str(sample_item)
                print(f"   🔍 Sample: '{sample_text}' at {sample_box}")
                print(f"   📐 OCR format: {type(rec_texts[0]) if rec_texts else 'empty'}")
            
            print(f"   📊 Extracted: {len(rec_texts)} text regions, {len(rec_boxes)} coordinate boxes")
            
            if not rec_texts:
                print("   ⚠️  No text regions found")
                return self._create_result_dict(input_path, str(redacted_image), 0, 0, 0, time.time() - start_time)
            
            # Step 1.5: Analyze Dashboard Layout (coordinate-based context)
            print("🗺️  Step 1.5: Dashboard layout analysis (coordinate-based context)...")
            from tools.dashboard_layout_analyzer import DashboardLayoutAnalyzer
            layout_analyzer = DashboardLayoutAnalyzer()
            
            # Extract just the coordinate tuples and text strings
            boxes_only = rec_boxes
            texts_only = [t[0] if isinstance(t, tuple) else t for t in rec_texts]
            
            # Get layout context for each text region
            layout_contexts = layout_analyzer.analyze_layout(
                boxes_only, texts_only, w_cv2, h_cv2
            )
            
            # Step 2: Apply Refined Hybrid Analysis (Structural + PII) WITH layout context
            print("🛡️  Step 2: Refined hybrid structural + PII analysis (with layout context)...")
            regions, stats = self.hybrid_analyzer.analyze_with_coordinates(
                rec_texts, rec_boxes, layout_contexts=layout_contexts
            )
            
            # Convert regions to pipeline format with debug info
            forced_decisions = {}
            ambiguous_regions = []
            
            print(f"   🔍 Debug: Processing {len(regions)} regions for decisions...")
            
            for i, region in enumerate(regions):
                # Use enumeration index instead of region.index to avoid mismatches
                if region.decision == 'POP1':
                    forced_decisions[i] = {
                        'policy': 'POP1',
                        'reason': region.reason,
                        'method': 'refined_hybrid_structural',
                        'confidence': 0.95
                    }
                elif region.decision == 'POP2':
                    forced_decisions[i] = {
                        'policy': 'POP2', 
                        'reason': region.reason,
                        'method': 'refined_hybrid_pii_filter',
                        'confidence': 0.90
                    }
                else:
                    ambiguous_regions.append(i)
            
            print(f"   🔍 Debug: {len(forced_decisions)} forced, {len(ambiguous_regions)} ambiguous")
            
            print(f"   ✅ {len(forced_decisions)} regions handled by refined hybrid analysis")
            print(f"   🛡️  Structural preservation: {stats['preservation_rate']:.1%}")
            print(f"   🧠 Ambiguous regions for AI: {len(ambiguous_regions)}")
            print(f"   📉 AI workload reduction: {stats['ai_workload_reduction']:.1f}%")
            
            # Step 3: AI Vision Analysis (only for ambiguous regions)
            ai_decisions = {}
            vision_result = None
            
            if self.use_ai_vision and self.ai_analyzer and ambiguous_regions:
                print("🧠 Step 3: AI analysis of ambiguous regions...")
                
                # Convert regions to legacy format for AI analyzer
                from tools.image_processor import TextRegion, ImageAnalysisResult
                import cv2
                
                # Get image dimensions
                image = cv2.imread(input_path)
                height, width = image.shape[:2]
                
                # Create TextRegion objects
                text_regions = []
                for region in regions:
                    text_regions.append(TextRegion(
                        text=region.text,
                        bbox=region.bbox,
                        confidence=region.confidence
                    ))
                
                # DEBUG: Check for index mismatches
                print(f"   🔍 Debug: text_regions length: {len(text_regions)}")
                print(f"   🔍 Debug: ambiguous_regions: {ambiguous_regions[:5]}...")  # Show first 5
                
                # Filter ambiguous_regions to only valid indices
                valid_ambiguous_regions = [i for i in ambiguous_regions if i < len(text_regions)]
                print(f"   🔍 Debug: valid_ambiguous_regions: {len(valid_ambiguous_regions)}/{len(ambiguous_regions)}")
                
                # Create legacy OCR result for AI analyzer
                ocr_result = ImageAnalysisResult(
                    text_regions=text_regions,
                    image_dimensions=(width, height),
                    processing_time=0.0
                )
                
                if valid_ambiguous_regions:
                    vision_result = self.ai_analyzer.analyze_image_context(
                        input_path, ocr_result, preferred_provider=self.ai_provider,
                        focus_regions=valid_ambiguous_regions  # Only use valid indices
                    )
                else:
                    print("   ⚠️  No valid ambiguous regions for AI analysis")
                    vision_result = None
                
                # Extract AI decisions (handle both dict and object responses)
                if vision_result:
                    decisions_list = None
                    
                    # Handle dict response
                    if isinstance(vision_result, dict):
                        decisions_list = vision_result.get('decisions', [])
                    # Handle object response
                    elif hasattr(vision_result, 'decisions'):
                        decisions_list = vision_result.decisions
                    
                    # Process decisions
                    if decisions_list:
                        for i, decision in enumerate(decisions_list):
                            if i < len(valid_ambiguous_regions):  # Use valid indices
                                region_id = valid_ambiguous_regions[i]
                                
                                # Handle dict decision
                                if isinstance(decision, dict):
                                    ai_decisions[region_id] = {
                                        'policy': decision.get('policy', 'POP1'),
                                        'reason': decision.get('reasoning', 'AI analysis'),
                                        'method': 'ai_analysis',
                                        'confidence': decision.get('confidence', 0.8)
                                    }
                                # Handle object decision
                                else:
                                    ai_decisions[region_id] = {
                                        'policy': decision.policy,
                                        'reason': decision.reasoning,
                                        'method': 'ai_analysis',
                                        'confidence': decision.confidence
                                    }
                    
                    # Collect AI-suggested patterns for learning
                    suggested_patterns = None
                    if isinstance(vision_result, dict):
                        suggested_patterns = vision_result.get('suggested_patterns', [])
                    elif hasattr(vision_result, 'suggested_patterns'):
                        suggested_patterns = vision_result.suggested_patterns
                    
                    if suggested_patterns and self.pattern_learner:
                        print(f"   🎓 AI suggested {len(suggested_patterns)} new patterns for learning")
                        self.pattern_learner.add_suggested_patterns(suggested_patterns, str(input_path))
                
            elif ambiguous_regions:
                print("🔍 Step 3: Conservative fallback for ambiguous regions (AI unavailable)...")
                # Conservative fallback: check if region looks like sensitive data
                for region_id in ambiguous_regions:
                    if region_id < len(regions):  # Safety check
                        region = regions[region_id]
                        text = region.text.strip()
                        
                        # DASHBOARD-FIRST heuristics: Assume business metrics unless proven PII
                        is_number = text.replace(',', '').replace('.', '').replace('%', '').isdigit()
                        looks_like_percentage = '%' in text
                        looks_like_name = (len(text) >= 4 and len(text) <= 15 and 
                                         text[0].isupper() and text.isalpha() and
                                         not text.isupper())  # Not all caps (which are labels)
                        is_all_caps = text.isupper() and len(text) > 2  # Likely a label/header
                        
                        # Decision logic - HEAVILY favor preservation for dashboards
                        if is_number or looks_like_percentage:
                            # ALL numbers are business metrics in dashboards
                            policy = 'POP1'
                            reason = 'Dashboard metric/statistic'
                        elif is_all_caps:
                            # All caps = headers/labels, not names
                            policy = 'POP1'
                            reason = 'UI label (all caps)'
                        elif looks_like_name:
                            # Only redact if it looks like a personal name
                            policy = 'POP2'
                            reason = 'Potential personal name'
                        else:
                            # Default: PRESERVE for business context
                            policy = 'POP1'
                            reason = 'Business context - default preserve'
                        
                        ai_decisions[region_id] = {
                            'policy': policy,
                            'reason': reason,
                            'method': 'conservative_heuristic',
                            'confidence': 0.6
                        }
                        print(f"   {'🔒' if policy == 'POP2' else '🛡️'} '{text[:30]}...' → {policy} ({reason})")
            
            # Combine all decisions
            all_decisions = {**forced_decisions, **ai_decisions}
            
            # Extract redaction QUADS (not just bboxes) from regions
            redaction_quads = []
            for region_id, decision in all_decisions.items():
                if decision['policy'] in ['POP2', 'POP3'] and region_id < len(regions):
                    region = regions[region_id]
                    # Get the original quad from OCR (region_id matches rec_quads index)
                    if region_id < len(rec_quads):
                        quad = rec_quads[region_id]
                        redaction_quads.append(quad)
                        if len(redaction_quads) <= 10:  # Print first 10 for debugging
                            print(f"   🎯 {decision['policy']}: '{region.text[:30]}...' quad shape:{quad.shape} → {decision['method']}")
                    else:
                        print(f"   ⚠️  Skipping '{region.text[:30]}...' - no matching quad")
            
            print(f"   📊 Total redaction quads: {len(redaction_quads)}")
            
            # Step 3.5: Create DEBUG visualization with original QUADS to avoid AABB drift
            debug_viz_path = output_path / f"{base_name}_debug_quads.png"
            print("📊 Creating debug quad visualization (cv2 polylines)...")
            self.image_processor.debug_redaction_quads(
                input_path, rec_quads, str(debug_viz_path)
            )
            
            # Step 4: Apply Smart Quad-Based Redactions
            print("🎨 Step 4: Applying smart quad-based redactions...")
            success = self.image_processor.redact_quads_smart(
                input_path, 
                redaction_quads, 
                str(redacted_image),
                pad_px=3,         # Expand quads slightly to cover antialiased edges
                merge_kernel=3,   # Merge gaps between adjacent text
                mode="black"      # Use solid black redaction
            )
            
            if not success:
                raise ValueError("Failed to apply redactions")
            
            # Step 4.5: Save detailed debug decisions (for troubleshooting)
            debug_decisions_file = output_path / f"{base_name}_debug_decisions.txt"
            with open(debug_decisions_file, 'w', encoding='utf-8') as f:
                f.write("=" * 80 + "\n")
                f.write(f"DETAILED REDACTION DECISIONS: {base_name}\n")
                f.write("=" * 80 + "\n\n")
                
                for i, region in enumerate(regions):
                    decision = all_decisions.get(i, {'policy': 'UNKNOWN', 'method': 'N/A'})
                    layout_ctx = layout_contexts.get(i, 'unknown') if layout_contexts else 'unknown'
                    
                    f.write(f"Region {i:3d}: {decision['policy']:<4s} | {layout_ctx:<15s} | '{region.text[:40]:<40s}'\n")
                    f.write(f"           Bbox: {region.bbox}\n")
                    f.write(f"           Reason: {decision.get('reason', region.reason)}\n")
                    f.write(f"           Method: {decision['method']}\n")
                    f.write("-" * 80 + "\n")
                
                f.write(f"\n{'='*80}\n")
                f.write(f"SUMMARY:\n")
                f.write(f"  Total regions: {len(regions)}\n")
                f.write(f"  Preserved (POP1): {len([d for d in all_decisions.values() if d['policy'] == 'POP1'])}\n")
                f.write(f"  Redacted (POP2/3): {len([d for d in all_decisions.values() if d['policy'] in ['POP2', 'POP3']])}\n")
                f.write(f"{'='*80}\n")
            
            print(f"   📝 Debug decisions saved: {debug_decisions_file.name}")
            
            # Step 5: Save Analysis JSON
            print("💾 Step 5: Saving analysis results...")
            
            # Create analysis data with refined hybrid results
            preserved_count = len([d for d in all_decisions.values() if d['policy'] == 'POP1'])
            redacted_count = len([d for d in all_decisions.values() if d['policy'] in ['POP2', 'POP3']])
            
            analysis_data = {
                'summary': {
                    'input_file': str(input_path),
                    'output_file': str(redacted_image),
                    'processing_time': time.time() - start_time,
                    'total_text_regions': len(regions),
                    'preserved_regions': preserved_count,
                    'redacted_regions': redacted_count,
                    'preservation_rate': preserved_count / len(regions) if regions else 0,
                    'redaction_rate': redacted_count / len(regions) if regions else 0,
                    'analysis_method': 'refined_hybrid_structural_pii'
                },
                'text_regions': [
                    {
                        'id': i,
                        'text': region.text,
                        'bbox': region.bbox,
                        'confidence': region.confidence,
                        'structure_type': region.structure_type,
                        'ai_policy': all_decisions.get(i, {}).get('policy', 'N/A'),
                        'ai_reasoning': all_decisions.get(i, {}).get('reason', 'No decision'),
                        'method': all_decisions.get(i, {}).get('method', 'none'),
                        'redacted': all_decisions.get(i, {}).get('policy') in ['POP2', 'POP3']
                    }
                    for i, region in enumerate(regions)
                ],
                'statistics': stats
            }
            
            with open(analysis_json, 'w', encoding='utf-8') as f:
                json.dump(analysis_data, f, indent=2, ensure_ascii=False)
            
            print(f"   📄 Analysis saved: {analysis_json.name}")
            
            # Step 6: Create Visualization (if requested)
            if create_visualization:
                from tools.image_processor import TextRegion, ImageAnalysisResult
                import cv2
                
                # Get image dimensions
                img = cv2.imread(input_path)
                height, width = img.shape[:2]
                
                viz_path = output_path / f"{base_name}_visualization.png"
                # Convert regions back to legacy format for visualization
                legacy_ocr_result = ImageAnalysisResult(
                    text_regions=[TextRegion(text=r.text, bbox=r.bbox, confidence=r.confidence) for r in regions],
                    image_dimensions=(width, height),
                    processing_time=0.0
                )
                self.image_processor.visualize_text_regions(
                    input_path, legacy_ocr_result, str(viz_path)
                )
                print(f"📊 Debug visualization saved: {viz_path.name}")
            
            # Compile results
            processing_time = time.time() - start_time
            total_regions = len(regions)
            redacted_regions = len(redaction_quads)
            preserved_regions = preserved_count
            
            result = self._create_result_dict(
                input_path, str(redacted_image), total_regions, redacted_regions, 
                preserved_regions, processing_time
            )
            
            print(f"✅ Pipeline completed in {processing_time:.2f}s")
            print(f"   📊 {total_regions} regions analyzed, {redacted_regions} redacted, {preserved_regions} preserved")
            print(f"   🎯 Files created: {redacted_image.name}, {analysis_json.name}")
            
            return result
            
        except Exception as e:
            print(f"❌ Pipeline failed: {e}")
            return self._create_error_result(input_path, str(e), time.time() - start_time)
    
    def export_learned_patterns(self, output_path: str = "outputs/learned_patterns.yaml", 
                               min_confidence: float = 0.8, min_suggestions: int = 2):
        """
        Export AI-learned patterns to YAML for review and integration
        
        Args:
            output_path: Where to save the patterns
            min_confidence: Minimum confidence threshold
            min_suggestions: Minimum times pattern was suggested
        
        Returns:
            Number of patterns exported
        """
        if not self.pattern_learner:
            print("❌ Pattern learner not initialized (AI vision disabled)")
            return 0
        
        return self.pattern_learner.export_to_yaml(
            output_path, 
            min_confidence=min_confidence,
            min_suggestions=min_suggestions
        )
    
    def batch_redact_images(self, input_directory: str, output_directory: str, 
                           image_extensions: List[str] = None) -> List[dict]:
        """
        Process multiple images in batch
        
        Args:
            input_directory: Directory containing input images
            output_directory: Directory for redacted outputs
            image_extensions: List of file extensions to process
            
        Returns:
            List[dict]: Results for each processed image
        """
        if image_extensions is None:
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
        input_path = Path(input_directory)
        output_path = Path(output_directory)
        
        # Create output directory if it doesn't exist
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(input_path.glob(f"*{ext}"))
            image_files.extend(input_path.glob(f"*{ext.upper()}"))
        
        print(f"🗂️  Found {len(image_files)} images to process")
        
        results = []
        
        for i, image_file in enumerate(image_files, 1):
            print(f"\n📸 Processing {i}/{len(image_files)}: {image_file.name}")
            
            # Generate output filename
            output_file = output_path / f"{image_file.stem}_redacted{image_file.suffix}"
            
            # Process image
            result = self.redact_image(str(image_file), str(output_file))
            results.append(result)
        
        # Print batch summary
        successful = sum(1 for r in results if r['success'])
        total_redacted = sum(r['redacted_regions'] for r in results if r['success'])
        
        print(f"\n📊 Batch Processing Complete:")
        print(f"   ✅ {successful}/{len(image_files)} images processed successfully")
        print(f"   🎯 {total_redacted} total regions redacted")
        
        return results
    
    def _extract_redaction_coordinates_from_decisions(self, all_decisions: dict, 
                                                    text_regions) -> List[Tuple[int, int, int, int]]:
        """Extract coordinates for regions marked for POP2/POP3 redaction"""
        redaction_coords = []
        
        for region_id, decision in all_decisions.items():
            if decision['policy'] in ["POP2", "POP3"] and region_id < len(text_regions):
                region = text_regions[region_id]
                redaction_coords.append(region.bbox)
                action = "MASKING" if decision['policy'] == "POP2" else "ENCRYPTING"
                method = decision.get('method', 'unknown')
                print(f"   🎯 {action} ({method}): '{region.text[:30]}...'")
        
        return redaction_coords
    
    def _extract_redaction_coordinates(self, decisions, text_regions) -> List[Tuple[int, int, int, int]]:
        """Legacy method - Extract coordinates for regions marked for POP2/POP3 redaction"""
        redaction_coords = []
        
        for decision in decisions:
            if decision.policy in ["POP2", "POP3"] and decision.region_id < len(text_regions):
                region = text_regions[decision.region_id]
                redaction_coords.append(region.bbox)
                action = "MASKING" if decision.policy == "POP2" else "ENCRYPTING"
                print(f"   🎯 {action}: '{decision.text}' - {decision.reasoning[:40]}...")
        
        return redaction_coords
    
    def _apply_local_heuristics(self, text_regions) -> List[Tuple[int, int, int, int]]:
        """
        Apply local heuristics when AI vision is disabled
        More aggressive redaction without context understanding
        """
        redaction_coords = []
        
        for region in text_regions:
            # Simple heuristics - redact potential data, preserve UI elements
            should_redact = False
            
            if region.context_type == "potential_data":
                should_redact = True
            elif any(char.isdigit() for char in region.text) and len(region.text) > 6:
                should_redact = True  # Likely SSN, credit card, etc.
            elif '@' in region.text and '.' in region.text:
                should_redact = True  # Email address
            
            if should_redact:
                redaction_coords.append(region.bbox)
                print(f"   🎯 Redacting (heuristic): '{region.text}'")
        
        return redaction_coords
    
    def _apply_local_heuristics_to_regions(self, text_regions, region_ids) -> dict:
        """
        Apply local heuristics to specific regions and return decisions dict
        """
        decisions = {}
        
        for i, region in enumerate(text_regions):
            region_id = region_ids[i]
            
            # Simple heuristics - redact potential data, preserve UI elements
            should_redact = False
            policy = "POP1"  # Default: preserve
            reason = "Local heuristic: likely UI element"
            
            # Check for data patterns
            if any(char.isdigit() for char in region.text):
                if len(region.text) > 6:
                    should_redact = True
                    policy = "POP2"
                    reason = "Local heuristic: contains numbers (likely data)"
                elif '@' in region.text and '.' in region.text:
                    should_redact = True
                    policy = "POP2"
                    reason = "Local heuristic: email pattern"
            
            decisions[region_id] = {
                'policy': policy,
                'reason': reason,
                'method': 'local_heuristic',
                'confidence': 0.6
            }
            
            if should_redact:
                print(f"   🎯 Local redaction: '{region.text[:30]}...' -> {policy}")
            else:
                print(f"   🟢 Local preserve: '{region.text[:30]}...' -> {policy}")
        
        return decisions
    
    def _create_result_dict(self, input_path: str, output_path: str, total_regions: int,
                           redacted_regions: int, preserved_regions: int, 
                           processing_time: float) -> dict:
        """Create standardized result dictionary"""
        return {
            'success': True,
            'input_path': input_path,
            'output_path': output_path,
            'total_regions': total_regions,
            'redacted_regions': redacted_regions,
            'preserved_regions': preserved_regions,
            'redaction_rate': redacted_regions / total_regions if total_regions > 0 else 0,
            'preservation_rate': preserved_regions / total_regions if total_regions > 0 else 0,
            'processing_time': processing_time,
            'ai_vision_used': self.use_ai_vision
        }
    
    def _create_analysis_json(self, input_path: str, ocr_result, vision_result, 
                             redaction_regions: List, processing_time: float) -> dict:
        """Create detailed analysis JSON with confidence scores and findings"""
        
        # Convert text regions to serializable format
        text_regions_data = []
        for i, region in enumerate(ocr_result.text_regions):
            region_data = {
                "id": i,
                "text": region.text,
                "coordinates": {
                    "x1": region.bbox[0],
                    "y1": region.bbox[1], 
                    "x2": region.bbox[2],
                    "y2": region.bbox[3]
                },
                "ocr_confidence": region.confidence,
                "initial_classification": region.context_type
            }
            
            # Add AI decision if available
            if vision_result and i < len(vision_result.decisions):
                decision = vision_result.decisions[i]
                region_data.update({
                    "ai_policy": decision.policy,
                    "ai_confidence": decision.confidence,
                    "ai_reasoning": decision.reasoning,
                    "upgrade_downgrade": decision.upgrade_downgrade,
                    "redacted": decision.policy in ["POP2", "POP3"]
                })
            else:
                region_data.update({
                    "ai_policy": "N/A",
                    "ai_confidence": 0.0,
                    "ai_reasoning": "Local heuristics used",
                    "upgrade_downgrade": "none",
                    "redacted": False
                })
            
            text_regions_data.append(region_data)
        
        # Create comprehensive analysis
        analysis = {
            "metadata": {
                "input_file": Path(input_path).name,
                "processing_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "processing_time_seconds": round(processing_time, 2),
                "ai_vision_used": self.use_ai_vision,
                "ai_provider": self.ai_provider if self.use_ai_vision else "none",
                "image_dimensions": {
                    "width": ocr_result.image_dimensions[0],
                    "height": ocr_result.image_dimensions[1]
                }
            },
            "summary": {
                "total_text_regions": len(ocr_result.text_regions),
                "redacted_regions": len(redaction_regions),
                "preserved_regions": len(ocr_result.text_regions) - len(redaction_regions),
                "redaction_rate": len(redaction_regions) / len(ocr_result.text_regions) if ocr_result.text_regions else 0,
                "policy_breakdown": {
                    "POP1_preserve": 0,
                    "POP2_mask": 0, 
                    "POP3_encrypt": 0
                }
            },
            "ui_understanding": vision_result.ui_understanding if vision_result else {
                "page_type": "unknown",
                "layout_description": "AI analysis not performed",
                "application_type": "unknown"
            },
            "text_regions": text_regions_data,
            "redaction_coordinates": [
                {
                    "x1": coords[0],
                    "y1": coords[1],
                    "x2": coords[2], 
                    "y2": coords[3]
                } for coords in redaction_regions
            ]
        }
        
        # Calculate policy breakdown
        if vision_result:
            for decision in vision_result.decisions:
                if decision.policy == "POP1":
                    analysis["summary"]["policy_breakdown"]["POP1_preserve"] += 1
                elif decision.policy == "POP2":
                    analysis["summary"]["policy_breakdown"]["POP2_mask"] += 1
                elif decision.policy == "POP3":
                    analysis["summary"]["policy_breakdown"]["POP3_encrypt"] += 1
        
        return analysis
    
    def _create_error_result(self, input_path: str, error_message: str, 
                            processing_time: float) -> dict:
        """Create error result dictionary"""
        return {
            'success': False,
            'input_path': input_path,
            'error': error_message,
            'processing_time': processing_time,
            'ai_vision_used': self.use_ai_vision
        }


def main():
    """
    Demo: Process all images in data folder with Groq Llama 4 Scout
    """
    print("🎯 Image PII Redaction Pipeline - Groq Demo")
    
    # Initialize pipeline with Groq AI vision
    pipeline = ImagePIIRedactionPipeline(
        use_ai_vision=True,
        ai_provider="groq"  # Uses Llama 4 Scout for vision analysis
    )
    
    # Find all images in data folder
    data_dir = Path("data")
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(data_dir.glob(f"*{ext}"))
        image_files.extend(data_dir.glob(f"*{ext.upper()}"))
        # Also check subdirectories
        image_files.extend(data_dir.glob(f"**/*{ext}"))
        image_files.extend(data_dir.glob(f"**/*{ext.upper()}"))
    
    if not image_files:
        print(f"❌ No images found in {data_dir}")
        return
    
    print(f"📸 Found {len(image_files)} images to process")
    
    # Process each image
    for i, image_file in enumerate(image_files, 1):
        print(f"\n{'='*50}")
        print(f"🖼️  Processing {i}/{len(image_files)}: {image_file.name}")
        print(f"{'='*50}")
        
        try:
            result = pipeline.redact_image(
                str(image_file),
                output_dir="outputs",
                create_visualization=True
            )
            
            if result['success']:
                print(f"\n✅ Success:")
                print(f"   📊 Redaction Rate: {result['redaction_rate']:.1%}")
                print(f"   ⚡ Processing Time: {result['processing_time']:.2f}s")
                print(f"   🎯 {result['redacted_regions']}/{result['total_regions']} regions redacted")
            else:
                print(f"\n❌ Failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"\n💥 Error processing {image_file.name}: {e}")
    
    print(f"\n🎊 Processing complete! Check outputs/ folder for:")
    print(f"   📸 *_redacted.png - Redacted images")
    print(f"   📄 *_analysis.json - Detailed analysis with confidence scores")
    print(f"   📊 *_visualization.png - Debug visualizations")


if __name__ == "__main__":
    main()
