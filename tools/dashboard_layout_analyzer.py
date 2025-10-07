"""
Dashboard Layout Analyzer
Analyzes coordinate patterns to identify UI structure (tables, legends, headers, etc.)
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class LayoutRegion:
    """Represents a detected layout region"""
    region_type: str  # 'table', 'legend', 'header', 'navigation', 'widget_title'
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    text_indices: List[int]  # Indices of text regions in this layout region
    confidence: float


class DashboardLayoutAnalyzer:
    """
    Analyzes dashboard screenshots to identify structural elements by coordinates
    """
    
    def analyze_layout(self, text_boxes: List[Tuple[int, int, int, int]], 
                       texts: List[str], 
                       image_width: int, 
                       image_height: int) -> Dict[int, str]:
        """
        Analyze text box positions to determine UI context
        
        Returns: Dict mapping text_index -> context_type
        """
        print(f"   🔍 Analyzing dashboard layout from {len(text_boxes)} text regions...")
        
        contexts = {}
        
        # PRIORITY ORDER: Navigation > Widget Titles > Legends > Headers > Tables > Content
        # After initial context detection we also run a grid-classifier to mark
        # dense rows as `header` / `table_cell`.
        # NOTE: NO METRICS - all numbers are data and must be redacted
        
        # Step 1: Identify navigation FIRST (top bar, y < 90) - HIGHEST PRIORITY
        nav_indices = self._detect_navigation(text_boxes, texts, image_width)
        for idx in nav_indices:
            contexts[idx] = 'navigation'
        
        # Step 2: Identify widget titles (section headers, multi-word titles)
        widget_title_indices = self._detect_widget_titles(text_boxes, texts, image_width, image_height)
        for idx in widget_title_indices:
            if idx not in contexts:
                contexts[idx] = 'widget_title'
        
        # Step 4: Identify legends (small clusters in corners)
        legend_indices = self._detect_legends(text_boxes, texts, image_width, image_height)
        for idx in legend_indices:
            if idx not in contexts:
                contexts[idx] = 'legend'
        
        # Step 5: Identify headers (all-caps, specific y-position)
        header_indices = self._detect_headers(text_boxes, texts, image_height)
        for idx in header_indices:
            if idx not in contexts:
                contexts[idx] = 'header'
        
        # Step 6: Identify table structures (aligned rows/columns) - LOWEST PRIORITY
        table_indices = self._detect_tables(text_boxes, texts)
        for idx in table_indices:
            if idx not in contexts:
                contexts[idx] = 'table_cell'
        
        # Step 7: Grid classifier – upgrade dense first row to headers, rest to table cells
        grid_map = self._grid_classify(text_boxes)
        for idx, gtype in grid_map.items():
            if idx not in contexts:
                contexts[idx] = gtype
        table_indices = self._detect_tables(text_boxes, texts)
        for idx in table_indices:
            if idx not in contexts:  # Don't override navigation/legend/header
                contexts[idx] = 'table_cell'
        
        # Step 5: Everything else is 'content'
        for idx in range(len(text_boxes)):
            if idx not in contexts:
                contexts[idx] = 'content'
        
        # Statistics
        context_counts = defaultdict(int)
        for context in contexts.values():
            context_counts[context] += 1
        
        print(f"   📊 Layout Analysis: {dict(context_counts)}")
        
        return contexts
    
    def _detect_metrics(self, boxes: List, texts: List, img_width: int, img_height: int) -> List[int]:
        """Detect large metric numbers (dashboard KPIs like '19806', '26383')"""
        metric_indices = []
        
        # First, group boxes by Y to identify table rows (dense areas)
        rows = defaultdict(list)
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            row_key = y1 // 20  # Group by 20px bands
            rows[row_key].append((idx, x1, y1, x2, y2, texts[idx]))
        
        # Identify dense table areas (rows with 3+ aligned items)
        dense_rows = set()
        for row_key, row_items in rows.items():
            if len(row_items) >= 3:
                # Check if they have distinct X positions (columns)
                x_positions = [item[1] for item in row_items]
                if len(set([x // 50 for x in x_positions])) >= 2:
                    dense_rows.add(row_key)
        
        for idx, ((x1, y1, x2, y2), text) in enumerate(zip(boxes, texts)):
            # Metrics are:
            # - Pure numbers (no letters)
            # - 3-6 digits (large enough to be meaningful)
            # - Visually prominent (large bbox OR isolated positioning)
            # - NOT in dense table rows (where data lives)
            
            width = x2 - x1
            height = y2 - y1
            row_key = y1 // 20
            
            # Check if it's a pure number
            text_clean = text.replace(',', '').replace('.', '').strip()
            is_number = text_clean.isdigit()
            is_significant = 3 <= len(text_clean) <= 6  # 3-6 digit numbers
            has_large_bbox = height > 20 or width > 40  # Visually prominent
            not_in_dense_table = row_key not in dense_rows  # Not in table rows
            
            # Also check if it's isolated (not surrounded by many other boxes)
            is_isolated = not_in_dense_table
            
            if is_number and is_significant and (has_large_bbox or is_isolated):
                metric_indices.append(idx)
        
        return metric_indices
    
    def _detect_widget_titles(self, boxes: List, texts: List, img_width: int, img_height: int) -> List[int]:
        """Detect widget/section titles (e.g., 'Files Owned by Stale Users')"""
        title_indices = []
        
        # First pass: Find title rows (groups of words at same Y position in title area)
        title_rows = defaultdict(list)
        for idx, ((x1, y1, x2, y2), text) in enumerate(zip(boxes, texts)):
            # Title area: below navigation (y > 100), above tables (y < 280)
            in_title_area = 100 < y1 < 280
            
            if in_title_area:
                # Group by Y position (within 10px tolerance)
                row_key = y1 // 10
                title_rows[row_key].append((idx, x1, y1, x2, y2, text))
        
        # Second pass: Identify title rows (3+ words horizontally arranged)
        for row_key, row_items in title_rows.items():
            if len(row_items) >= 3:
                # Sort by X position
                row_items_sorted = sorted(row_items, key=lambda item: item[1])
                
                # Check if they form a horizontal sequence (reasonable spacing)
                word_texts = [item[5] for item in row_items_sorted]
                combined_text = ' '.join(word_texts)
                
                # Common title patterns
                title_keywords = ['Files', 'Owned', 'Stale', 'Users', 'Open', 'Access', 
                                 'Ownership', 'Summary', 'Inconsistent', 'Permissions',
                                 'Active', 'Inactive', 'with', 'by']
                
                # If 3+ words and contains title keywords, it's likely a widget title
                matching_keywords = sum(1 for word in word_texts if word in title_keywords)
                
                if matching_keywords >= 2:  # At least 2 title-like words
                    for item in row_items_sorted:
                        title_indices.append(item[0])  # item[0] is idx
        
        return title_indices
    
    def _detect_tables(self, boxes: List, texts: List) -> List[int]:
        """Detect table structures by finding aligned rows/columns"""
        table_indices = []
        
        # Group boxes by Y coordinate (rows)
        rows = defaultdict(list)
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            # Bucket by ~20px vertical bands
            row_key = y1 // 20
            rows[row_key].append((idx, x1, y1, x2, y2))
        
        # Find rows with 3+ aligned elements (likely table rows)
        for row_key, row_boxes in rows.items():
            if len(row_boxes) >= 3:
                # Check if they're horizontally spaced (columns)
                x_positions = sorted([b[1] for b in row_boxes])  # b[1] is x1
                
                # If we have distinct X positions, it's likely a table
                if len(set([x // 50 for x in x_positions])) >= 2:
                    for idx, _, _, _, _ in row_boxes:
                        table_indices.append(idx)
        
        return table_indices
    
    def _detect_headers(self, boxes: List, texts: List, img_height: int) -> List[int]:
        """Detect header text (all caps, specific positions)"""
        header_indices = []
        
        for idx, ((x1, y1, x2, y2), text) in enumerate(zip(boxes, texts)):
            # Headers are typically:
            # - All uppercase OR end with ':'
            # - In upper portion of rows
            # - Not in extreme top (navigation bar)
            
            is_all_caps = text.isupper() and len(text) >= 4
            ends_with_colon = text.endswith(':')
            
            # Table column headers often at y ~= 290-320 range
            in_header_row = 280 < y1 < 320
            
            if (is_all_caps or ends_with_colon) and in_header_row:
                header_indices.append(idx)
        
        return header_indices
    
    def _detect_legends(self, boxes: List, texts: List, img_width: int, img_height: int) -> List[int]:
        """Detect legend text (small clusters in corners/margins)"""
        legend_indices = []
        
        # Find legend clusters (small groups near charts/widgets)
        for idx, ((x1, y1, x2, y2), text) in enumerate(zip(boxes, texts)):
            # Common legend terms (status indicators)
            legend_terms = ['Inactive', 'Disabled', 'Expired', 'Active', 'Enabled', 'Folder', 
                           'Stale', 'Open', 'Closed']
            is_legend_term = text in legend_terms
            
            if not is_legend_term:
                continue
            
            # Legend positioning: 
            # 1. Left side of widgets (x < 20% width)
            # 2. Near top of widgets (y in 120-250)
            # 3. Small height (not large metric text)
            
            width = x2 - x1
            height = y2 - y1
            
            in_legend_x = x1 < img_width * 0.20  # Left 20% of screen
            in_legend_y = 120 < y1 < 250  # Below navigation, above table headers
            is_small_text = height < 20  # Small text, not large metrics
            
            if in_legend_x and in_legend_y and is_small_text:
                legend_indices.append(idx)
        
        return legend_indices
    
    # ------------------------ Grid classifier ---------------------------
    def _grid_classify(self, boxes: List[Tuple[int,int,int,int]]) -> Dict[int,str]:
        """Classify dense rows as header/table_cell."""
        rows = defaultdict(list)
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            rows[y1//20].append((idx, x1, x2))
        labels = {}
        # sort row keys top-down
        for row in sorted(rows):
            items = rows[row]
            if len(items) < 3:
                continue  # not dense
            xs = [x for _, x, _ in items]
            distinct = len(set([x//50 for x in xs]))
            if distinct < 2:
                continue
            # first dense row in that vertical zone ⇒ header
            for (idx, _, _) in items:
                # mark as header if nothing set yet
                labels.setdefault(idx, 'header')
            # rows below within same columns ⇒ table cells
            # find consecutive lower rows
            next_row = row + 1
            while next_row in rows and len(rows[next_row]) >= 3:
                for (idx, _, _) in rows[next_row]:
                    labels.setdefault(idx, 'table_cell')
                next_row += 1
        return labels

    # ------------------------ Navigation detection ---------------------
    def _detect_navigation(self, boxes: List, texts: List, img_width: int) -> List[int]:
        """Detect navigation bar text (top of screen)"""
        nav_indices = []
        
        for idx, ((x1, y1, x2, y2), text) in enumerate(zip(boxes, texts)):
            # Navigation bar: typically y < 90 (top bar)
            # Also check for second nav row: y between 65-90 (sub-navigation)
            in_top_bar = y1 < 90
            in_secondary_nav = 65 < y1 < 100
            
            # Common navigation terms
            nav_terms = ['File', 'Storage', 'Security', 'Risk', 'Endpoint', 'Configuration', 
                        'Support', 'Reports', 'Alert', 'Analysis', 'Audit', 'Overview',
                        'License', 'Dashboard']
            is_nav_term = any(term in text for term in nav_terms)
            
            # If in top area OR is a known nav term in upper area
            if in_top_bar or (in_secondary_nav and is_nav_term):
                nav_indices.append(idx)
        
        return nav_indices
