# Image PII Redaction Pipeline

**Local-only image redaction system using coordinate-based layout analysis + Tesseract OCR**

Automatically redacts sensitive data from screenshots while preserving UI structure for AI agents and documentation.

---

## 🎯 What This Does

Transforms screenshots with sensitive data into **UI skeleton templates**:

| Before | After |
|--------|-------|
| Dashboard with real metrics (19806 files) | Dashboard with structure preserved, all data redacted |
| User names, counts, identifiers visible | Only navigation, headers, labels visible |
| ❌ Can't share with AI agents | ✅ Safe to use for training/documentation |

**Use Cases:**
- Create safe training data for AI agents navigating UIs
- Document internal tools without exposing customer data
- Share dashboard examples in presentations
- Generate templates for UI testing

---

## 🚀 Quick Start

### Prerequisites

1. **Install Tesseract OCR** (system dependency):
   ```bash
   # Windows
   # Download from: https://github.com/UB-Mannheim/tesseract/wiki
   
   # Mac
   brew install tesseract
   
   # Linux
   sudo apt-get install tesseract-ocr
   ```

2. **Python 3.8+** required

### Installation

```bash
# Clone the repo
git clone <repo-url>
cd presidio4

# Install Python dependencies
pip install -r requirements.txt

# (Optional) Set up AI API keys for AI-assisted mode
cp .env.example .env
# Edit .env and add your API keys
```

### Run Your First Redaction

```bash
# Open the Jupyter notebook
jupyter notebook pipeline.ipynb

# Run Cell 1: Initialize local-only pipeline
# Run Cell 2: Process a single image (local-only mode)
```

**Example:**
```python
# Local-only mode (no AI, fastest)
result = pipeline_local.redact_image(
    "data/dashboard.png",
    output_dir="outputs/local_only"
)

# Result: dashboard_redacted.png with all data hidden
```

---

## 📊 Features

### Core Capabilities

- ✅ **Local-only processing** – No external API calls required
- ✅ **Fast** – ~0.5s per image after OCR initialization
- ✅ **Smart layout detection** – Distinguishes navigation vs data vs headers
- ✅ **Aggressive data redaction** – All numbers, names, IDs removed
- ✅ **UI preservation** – Navigation, headers, section titles kept
- ✅ **Multiple output formats** – Redacted image + debug visualizations + JSON

### What Gets Redacted (POP2)

- 📊 All numbers (metrics, counts, IDs)
- 👤 Personal names (detected by pattern)
- 🔢 Mixed alphanumeric (user123, abc456)
- 📱 Phone numbers, SSNs, emails (regex patterns)
- 🆔 Passport MRZ codes
- 📋 Table cell data values

### What Gets Preserved (POP1)

- 🧭 Navigation menus ("File Audit", "Reports", "Configuration")
- 📑 Section titles ("Files Owned by Stale Users")
- 📊 Column headers ("OWNER NAME", "FILE COUNT")
- 🏷️ UI labels ("Active", "Inactive", "Disabled")
- 📈 Percentage metrics (15%, 47%)
- 🔤 Small connector words ("by", "with", "on")

---

## 📁 Project Structure

```
presidio4/
├── pipeline.ipynb              # Main interface (Jupyter notebook)
├── main_pipeline.py            # Pipeline orchestration
├── requirements.txt            # Python dependencies
├── .env.example                # API key template
│
├── tools/                      # Core modules
│   ├── tesseract_ocr.py       # OCR extraction (Tesseract)
│   ├── dashboard_layout_analyzer.py  # Coordinate-based UI detection
│   ├── refined_hybrid_analyzer.py    # PII filtering + layout context
│   ├── ai_vision_analyzer.py         # (Optional) AI assistance
│   └── redaction_engine.py           # Polygon-based image redaction
│
├── data/                       # Input images
│   ├── pii_dash1.png
│   ├── pii_dash2.png
│   └── ...
│
└── outputs/                    # Results
    ├── local_only/             # Local-only results
    │   ├── *_redacted.png      # Final redacted image
    │   ├── *_debug_quads.png   # Debug: red/green boxes
    │   ├── *_debug_decisions.txt  # Decision log
    │   └── *_analysis.json     # Structured output
    └── with_ai/                # AI-assisted results
```

---

## 🛠️ Usage Modes

### 1. Local-Only Mode (Recommended)

**Fastest, no API keys needed, ~70% preservation rate**

```python
from main_pipeline import ImagePIIPipeline

pipeline = ImagePIIPipeline()
result = pipeline.redact_image(
    "data/dashboard.png",
    output_dir="outputs/local_only",
    create_visualization=True
)

print(f"✅ {result['preserved_regions']} regions preserved")
print(f"🔒 {result['redacted_regions']} regions redacted")
```

### 2. AI-Assisted Mode (Optional)

**Slightly better accuracy, requires API key**

```python
from main_pipeline import ImagePIIPipeline

pipeline = ImagePIIPipeline(use_ai=True, ai_provider="groq")
result = pipeline.redact_image(
    "data/dashboard.png",
    output_dir="outputs/with_ai"
)
```

### 3. Batch Processing

**Process entire dataset:**

```python
# See Cell 4 in pipeline.ipynb
from pathlib import Path

for img_path in Path("data").glob("*.png"):
    result = pipeline.redact_image(
        str(img_path),
        output_dir="outputs/batch"
    )
```

---

## 🧠 How It Works

### Architecture Overview

```
┌─────────────┐
│   Image     │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 1: OCR Extraction                 │
│  • Tesseract PSM 3 + PSM 11            │
│  • Extracts text + quad coordinates    │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 2: Layout Analysis                │
│  • Grid classifier (dense rows)         │
│  • Position-based context detection     │
│  • Labels: navigation/header/table_cell │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 3: FORCED Guardrails              │
│  • 59 structural patterns → POP1        │
│  • Navigation, titles, headers preserved│
│  • Numbers (≥3 digits) → POP2           │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 4: PII Pattern Matching           │
│  • Regex patterns (SSN, phone, email)   │
│  • Name detection (Capital + lowercase) │
│  • Alphanumeric IDs                     │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 5: (Optional) AI Ambiguous Cases  │
│  • Only ~20% of regions sent to AI      │
│  • Groq/OpenAI/Claude vision models     │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────┐
│  Step 6: Polygon Redaction              │
│  • Fill quads with black                │
│  • +2px padding + morphological closing │
└──────┬──────────────────────────────────┘
       │
       ▼
┌─────────────┐
│  Outputs:   │
│  • Redacted │
│  • Debug    │
│  • JSON     │
└─────────────┘
```

### Key Innovation: Layout Context

Instead of treating all text equally, we use **coordinate patterns** to classify text:

```python
if y < 90:                    → navigation
if row_density >= 3 and first_row: → header
if row_density >= 3 and data_row:  → table_cell
if multi_word and y < 250:    → widget_title
```

This allows aggressive data redaction while preserving UI skeleton.

---

## 📄 Output Files

For each input image `dashboard.png`:

| File | Description |
|------|-------------|
| `dashboard_redacted.png` | Final output with data redacted |
| `dashboard_debug_quads.png` | Visual debug: green=preserved, red=redacted |
| `dashboard_debug_decisions.txt` | Line-by-line decisions for every region |
| `dashboard_analysis.json` | Structured output (coordinates, decisions, stats) |
| `dashboard_visualization.png` | OCR text boxes overlay |

### Example Decision Log

```
Region  22: POP2 | table_cell | '43527'
           Bbox: (892, 148, 953, 164)
           Reason: Pure number (data value)
           Method: refined_hybrid_pii_filter
--------------------------------------------------------------------------------
Region  60: POP1 | navigation | 'Reports'
           Bbox: (258, 78, 291, 87)
           Reason: FORCED UI guardrail (navigation)
           Method: refined_hybrid_structural
```

---

## ⚙️ Configuration

### Environment Variables

Create `.env` file (optional for AI mode):

```bash
# AI API Keys (optional - only for AI-assisted mode)
GROQ_API_KEY=your_groq_key_here
OPENAI_API_KEY=your_openai_key_here
ANTHROPIC_API_KEY=your_anthropic_key_here
GEMINI_API_KEY=your_gemini_key_here

# Tesseract path (optional - only if not in PATH)
TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
```

### Customize PII Patterns

Edit patterns in `tools/refined_hybrid_analyzer.py`:

```python
self.pii_patterns = [
    r'^\d{3}-\d{2}-\d{4}$',  # SSN
    r'^\d{3}-\d{3}-\d{4}$',  # Phone
    # Add your patterns here
]
```

---

## 🔧 Troubleshooting

### Tesseract Not Found

```
Error: pytesseract.pytesseract.TesseractNotFoundError
```

**Solution:**
1. Install Tesseract (see Prerequisites)
2. Add to PATH or set in `.env`:
   ```bash
   TESSERACT_PATH=C:\Program Files\Tesseract-OCR\tesseract.exe
   ```

### Low Preservation Rate

If too much UI is being redacted:

1. Check `*_debug_decisions.txt` to see why regions are redacted
2. Adjust layout thresholds in `dashboard_layout_analyzer.py`
3. Add patterns to forced UI guardrails

### Data Leaking Through

If sensitive data not redacted:

1. Check `*_debug_decisions.txt` to see what was preserved
2. Add regex patterns to `pii_patterns` in `refined_hybrid_analyzer.py`
3. Lower number threshold (currently ≥3 digits)

---

## 📊 Performance Benchmarks

Tested on 1197×708 dashboard screenshots:

| Metric | Value |
|--------|-------|
| OCR extraction | ~0.3s (after first run) |
| Layout analysis | ~0.05s |
| PII filtering | ~0.1s |
| Redaction | ~0.05s |
| **Total (local-only)** | **~0.5s per image** |
| Preservation rate | 40-70% (UI skeleton) |
| Data redaction | 95%+ (all sensitive values) |

---

## 🎓 Learn More

- **Architecture Deep-Dive:** See `Team_Presentation_PII_Protection.md`
- **Example Notebooks:** See `pipeline.ipynb` cells with comments
- **Code Documentation:** Each module has inline docstrings

---

## 🤝 Contributing

This is an internal tool. For questions or improvements:

1. Review the decision logs for your use case
2. Adjust patterns/thresholds as needed
3. Share improvements with the team

---

## 📝 License

Internal use only - Company property

---

## 🙏 Credits

Built by Aurel  
Date: October 2025  
Uses: Tesseract OCR, Presidio, OpenCV
