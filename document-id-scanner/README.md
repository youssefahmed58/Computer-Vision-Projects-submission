# 📄 Document & ID Scanner

Turn a phone photo of a document or ID card into a clean, straightened scan, then read its text with OCR (English + Arabic). Runs entirely in Google Colab, so nothing needs to be installed on your computer.

## Features
- Automatic edge detection and perspective correction
- Image cleanup: color, grayscale, or black-and-white scan look
- Export as JPG and PDF
- OCR with [EasyOCR](https://github.com/JaidedAI/EasyOCR) (English + Arabic by default)
- Field extraction: dates, emails, phone numbers, long ID numbers, passport MRZ lines
- Egyptian 14-digit National ID decoding (birth date, governorate, gender)
- One-click ZIP download of all results

## Example

The `examples/` folder contains a harmless sample page you can use to test the notebook.

### 1. Input

| Clean page (`sample_document.png`) | Tilted "phone photo" (`sample_photo_simulated.jpg`) |
|---|---|
| <img src="examples/sample_document.png" width="320"> | <img src="examples/sample_photo_simulated.jpg" width="320"> |

The right-hand image is a simulated phone photo of the same page: tilted, on a dark background, with uneven lighting.

### 2. Scanned result

The scanner finds the four corners of the page, straightens it, and enhances it:

<img src="examples/sample_photo_scan.jpg" width="380">

(`examples/sample_document_scan.jpg` is the result for the clean page. It is already flat, so the scanner prints a warning that no edges were found and uses the full image. This is expected.)

### 3. OCR text (excerpt)

```text
Sample DOCX Document
This document is just a sample of a docx document.
It might include a table:
Heading 1   Heading 2   Heading 3
Entry 1
Entry 2
And some lorem ipsum:
Lorem ipsum dolor sit amet, consectetur adipiscing elit. Aenean dui neque, ...
```

The exact OCR output may differ slightly from run to run and between OCR engines.

### 4. Extracted fields

The sample page has no dates, emails, phone numbers or ID numbers, so every list in `fields.json` comes back empty:

```json
{
  "dates": [],
  "emails": [],
  "phones": [],
  "long_numbers": [],
  "mrz_lines": []
}
```

On a real ID card or form, these lists fill in with the values found in the text.

## Colab walkthrough

Screenshots of a full run in Google Colab on the sample page (full PDF: [`examples/colab_walkthrough.pdf`](examples/colab_walkthrough.pdf)):

| Install, settings and scanner functions | Scanner functions and upload |
|---|---|
| <img src="examples/colab_run/page-1.png" width="420"> | <img src="examples/colab_run/page-2.png" width="420"> |

| Scan and enhance (saves `scan.jpg` and `scan.pdf`) | OCR and field extraction |
|---|---|
| <img src="examples/colab_run/page-3.png" width="420"> | <img src="examples/colab_run/page-4.png" width="420"> |

## Quick start
1. Download `Document_ID_Scanner.ipynb` from this repository.
2. Open Google Colab, choose **File ▸ Upload notebook**, and select the file.
3. Run all cells (Runtime ▸ Run all). A GPU makes OCR faster but isn't required.
4. When asked, upload a photo. To try the example, use `examples/sample_photo_simulated.jpg` from this repo.
5. Look at the scan and OCR text, then download the ZIP of results at the end.

## Settings
Edit the settings cell in the notebook:

| Setting | Default | Description |
|---|---|---|
| `LANGS` | `["en", "ar"]` | OCR languages (any EasyOCR language code) |
| `MODE` | `"color"` | `"color"`, `"gray"` or `"bw"` |

## Tips for better results
- Use a plain, dark background and even lighting.
- Keep the whole document in frame and avoid heavy shadows.
- Always verify extracted numbers and dates manually, because OCR is not perfect.

## Project structure
```
document-id-scanner/
├── Document_ID_Scanner.ipynb   # the notebook
├── examples/                   # safe demo images + Colab walkthrough screenshots
├── requirements.txt
├── LICENSE
└── README.md
```

## Privacy
ID documents are sensitive. Colab runs on a temporary Google VM, so disconnect and delete the runtime when you finish. **Never commit real ID photos or scan outputs to this repository.** The included `.gitignore` blocks images and PDFs, except the demo files in `examples/`.

## Run locally (optional)
```bash
pip install -r requirements.txt
jupyter notebook Document_ID_Scanner.ipynb
```
The notebook uses `google.colab` for uploads and downloads, so local use needs small changes to those cells.

## License
MIT, see [LICENSE](LICENSE).
