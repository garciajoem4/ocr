import os
import re
import sys
import json
import logging
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify

# ── RapidOCR Setup ──────────────────────────────────────────────
try:
    from rapidocr_onnxruntime import RapidOCR
    ocr_engine = RapidOCR()
    print("RapidOCR engine loaded successfully", flush=True)
except Exception as e:
    print(f"Failed to load RapidOCR: {e}", flush=True)
    ocr_engine = None

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Cancel flag file path
CANCEL_FLAG = os.path.join(tempfile.gettempdir(), "rapidocr_cancel_flag")


def is_cancelled():
    """Check if a cancel has been requested."""
    if os.path.exists(CANCEL_FLAG):
        try:
            os.remove(CANCEL_FLAG)
        except OSError:
            pass
        return True
    return False


def extract_bib_numbers(text):
    """Extract standalone 1-5 digit numbers from OCR text."""
    if not text:
        return []
    numbers = re.findall(r'(?<!\d)(\d{1,5})(?!\d)', text)
    # Deduplicate while preserving order
    seen = set()
    unique = []
    for n in numbers:
        if n not in seen:
            seen.add(n)
            unique.append(n)
    return unique


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'online' if ocr_engine else 'degraded',
        'engine': 'rapidocr_onnxruntime',
    })


@app.route('/cancel', methods=['POST'])
def cancel():
    """Set the cancel flag to stop any in-progress OCR processing."""
    try:
        with open(CANCEL_FLAG, 'w') as f:
            f.write('1')
        return jsonify({'success': True, 'message': 'Cancel flag set'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/ocr', methods=['POST'])
def ocr():
    if not ocr_engine:
        return jsonify({'error': 'OCR engine not available'}), 503

    data = request.get_json()
    if not data or 'file_path' not in data:
        return jsonify({'error': 'file_path is required'}), 400

    file_path = data['file_path']
    if not os.path.isfile(file_path):
        return jsonify({'error': f'File not found: {file_path}'}), 404

    # Check cancel flag before processing
    if is_cancelled():
        return jsonify({'cancelled': True, 'text': '', 'bib_numbers': []})

    try:
        result, _ = ocr_engine(file_path)

        # Check cancel flag after processing
        if is_cancelled():
            return jsonify({'cancelled': True, 'text': '', 'bib_numbers': []})

        if not result:
            return jsonify({'text': '', 'bib_numbers': []})

        # result is a list of [box, text, confidence]
        full_text = ' '.join([line[1] for line in result if line[1]])
        bib_numbers = extract_bib_numbers(full_text)

        return jsonify({
            'text': full_text,
            'bib_numbers': bib_numbers,
        })

    except Exception as e:
        logging.error(f"OCR error for {file_path}: {e}")
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('RAPIDOCR_PORT', 5111))
    app.run(host='127.0.0.1', port=port, debug=False)