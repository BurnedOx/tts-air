import os
import torch
import numpy as np
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from neuttsair.neutts import NeuTTSAir
import logging
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global TTS model instance (preloaded)
tts_model: Optional[NeuTTSAir] = None

def load_tts_model():
    """Load and initialize the TTS model globally"""
    global tts_model
    
    if tts_model is None:
        logger.info("Loading TTS model...")
        try:
            tts_model = NeuTTSAir(
                backbone_repo="neuphonic/neutts-air-q8-gguf",
                backbone_device="cpu",
                codec_repo="neuphonic/neucodec-onnx-decoder",
                codec_device="cpu"
            )
            logger.info("TTS model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load TTS model: {str(e)}")
            raise

def load_reference_data(ref_codes_path: str, ref_text_path: str):
    """Load reference codes and text from files"""
    ref_codes = None
    ref_text = None
    
    # Load reference codes
    if ref_codes_path and os.path.exists(ref_codes_path):
        ref_codes = torch.load(ref_codes_path)
        logger.info(f"Loaded reference codes from {ref_codes_path}")
    
    # Load reference text
    if ref_text_path and os.path.exists(ref_text_path):
        with open(ref_text_path, "r") as f:
            ref_text = f.read().strip()
        logger.info(f"Loaded reference text from {ref_text_path}")
    
    return ref_codes, ref_text

def audio_chunk_generator(text: str, ref_codes, ref_text):
    """Generator that yields audio chunks as raw bytes"""
    try:
        logger.info(f"Starting TTS streaming for text: {text}")
        
        # Stream audio chunks
        for i, chunk in enumerate(tts_model.infer_stream(text, ref_codes, ref_text)):
            # Convert to int16 format (similar to basic_streaming_example.py)
            audio_chunk = (chunk * 32767).astype(np.int16)
            
            # Convert to bytes
            chunk_bytes = audio_chunk.tobytes()
            
            logger.info(f"Generated chunk {i+1}, size: {len(chunk_bytes)} bytes")
            
            yield chunk_bytes
            
        logger.info("TTS streaming completed")
        
    except Exception as e:
        logger.error(f"Error during TTS streaming: {str(e)}")
        raise

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": tts_model is not None
    })

@app.route('/tts/stream', methods=['POST'])
def tts_stream():
    """Streaming TTS endpoint"""
    try:
        # Parse request data
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        text = data.get('text')
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        # Optional reference parameters
        ref_codes_path = data.get('ref_codes_path', './samples/dave.pt')
        ref_text_path = data.get('ref_text_path', './samples/dave.txt')
        
        # Load reference data
        ref_codes, ref_text = load_reference_data(ref_codes_path, ref_text_path)
        
        # Create streaming response
        def generate():
            try:
                for chunk_bytes in audio_chunk_generator(text, ref_codes, ref_text):
                    yield chunk_bytes
            except Exception as e:
                logger.error(f"Streaming error: {str(e)}")
                # Send error as a final chunk (optional)
                error_msg = f"Error: {str(e)}".encode('utf-8')
                yield error_msg
        
        return Response(
            generate(),
            mimetype='application/octet-stream',
            headers={
                'Content-Type': 'application/octet-stream',
                'X-Sample-Rate': '24000',
                'X-Channels': '1',
                'X-Format': 'int16'
            }
        )
        
    except Exception as e:
        logger.error(f"Error in tts_stream endpoint: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/tts', methods=['POST'])
def tts_sync():
    """Synchronous TTS endpoint (non-streaming)"""
    try:
        # Parse request data
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON data provided"}), 400
        
        text = data.get('text')
        if not text:
            return jsonify({"error": "No text provided"}), 400
        
        # Optional reference parameters
        ref_codes_path = data.get('ref_codes_path', './samples/dave.pt')
        ref_text_path = data.get('ref_text_path', './samples/dave.txt')
        
        # Load reference data
        ref_codes, ref_text = load_reference_data(ref_codes_path, ref_text_path)
        
        # Generate audio (non-streaming)
        logger.info(f"Generating audio for text: {text}")
        audio = tts_model.infer(text, ref_codes, ref_text)
        
        # Convert to int16 format
        audio_int16 = (audio * 32767).astype(np.int16)
        
        # Convert to bytes
        audio_bytes = audio_int16.tobytes()
        
        logger.info(f"Generated audio size: {len(audio_bytes)} bytes")
        
        return Response(
            audio_bytes,
            mimetype='application/octet-stream',
            headers={
                'Content-Type': 'application/octet-stream',
                'X-Sample-Rate': '24000',
                'X-Channels': '1',
                'X-Format': 'int16',
                'X-Length': str(len(audio_bytes))
            }
        )
        
    except Exception as e:
        logger.error(f"Error in tts_sync endpoint: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Load the TTS model on startup
    load_tts_model()
    
    # Run the Flask app
    logger.info("Starting Flask TTS API server...")
    app.run(host='0.0.0.0', port=5000, debug=False)