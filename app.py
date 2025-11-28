import os
import logging
import tempfile
import shutil
import numpy as np
import soundfile as sf
import torch
import torchaudio
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from faster_whisper import WhisperModel
from speechbrain.inference import EncoderClassifier
from typing import Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice Emotion Analyzer")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
TEMP_DIR = Path(tempfile.gettempdir()) / "asr_temp"
os.makedirs(TEMP_DIR, exist_ok=True)

# Load models
def load_models():
    logger.info("Loading Whisper model...")
    whisper_model = WhisperModel(
        WHISPER_MODEL_SIZE,
        device=WHISPER_DEVICE,
        compute_type="int8_float16" if WHISPER_DEVICE != "cpu" else "float32"
    )
    
    logger.info("Loading enhanced emotion classifier...")
    try:
        ser = EncoderClassifier.from_hparams(
            source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
            run_opts={"device": WHISPER_DEVICE}
        )
    except Exception as e:
        logger.error(f"Failed to load emotion classifier: {str(e)}")
        raise

    return whisper_model, ser

whisper_model, ser = load_models()

# Enhanced emotion mapping with more granular categories
EMOTION_MAP = {
    "anger": "angry",
    "angry": "angry",
    "ang": "angry",
    "happiness": "happy",
    "happy": "happy",
    "hap": "happy",
    "excited": "happy",
    "exc": "happy",
    "sadness": "sad",
    "sad": "sad",
    "neu": "neutral",
    "neutral": "neutral",
    "fear": "fear",
    "fea": "fear",
    "disgust": "angry",
    "dis": "angry",
    "surprise": "surprised",
    "sur": "surprised",
    "frustrated": "angry",
    "fru": "angry",
    "cry": "cry",
    "joy": "happy"
}

EMOJI_MAP = {
    "neutral": "😐",
    "happy": "😊",
    "sad": "😢",
    "angry": "😠",
    "fear": "😨",
    "surprised": "😲",
    "shock": "😲",
    "cry": "😭",
    "excited": "🤩"
}

class TranscriptionResult(BaseModel):
    source_language: str
    transcript_original: str
    transcript_en: str
    emotion: str
    emotion_confidence: float
    emoji: str

def map_emotion_label(label: str) -> str:
    # Normalize input
    if label is None:
        return "neutral"
    if isinstance(label, list):
        label = label[0] if label else "neutral"
    label = str(label).strip().lower()
    # Direct map first
    if label in EMOTION_MAP:
        return EMOTION_MAP[label]
    # Fallback: substring match
    for key, value in EMOTION_MAP.items():
        if key in label:
            return value
    return "neutral"

def process_audio(data: np.ndarray, sample_rate: int) -> np.ndarray:
    """Enhanced audio processing for better emotion detection"""
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    
    # Normalize and apply gentle compression
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = np.tanh(data / max_val * 3)  # Soft clipping
    
    if sample_rate != 16000:
        duration = len(data) / sample_rate
        new_len = int(duration * 16000)
        data = np.interp(
            np.linspace(0, len(data), new_len, endpoint=False),
            np.arange(len(data)),
            data
        ).astype(np.float32)
    
    return data


def detect_emotion(audio_path: str) -> tuple:
    """Enhanced emotion detection with better audio handling"""
    try:
        data, sample_rate = sf.read(audio_path)
        
        if len(data) < 24000:  # 1.5 seconds at 16kHz
            raise ValueError("Audio too short for reliable emotion detection")
        
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        
        data = data / np.max(np.abs(data))
        data = np.sign(data) * np.power(np.abs(data), 0.8)
        
        # Save processed audio in the same temporary directory
        temp_dir = Path(audio_path).parent
        temp_path = temp_dir / "emotion_processed.wav"

        sf.write(temp_path, data, 16000, subtype="PCM_16")

        out = ser.classify_file(str(temp_path))


        
        if hasattr(out, 'probs'):
            probs = out.probs.squeeze().cpu().numpy()
        elif isinstance(out, (tuple, list)):
            probs = out[0].squeeze().cpu().numpy()
        else:
            probs = out.squeeze().cpu().numpy()
        
        labels = getattr(ser.hparams.label_encoder, 'labels', ["neutral", "happy", "sad", "angry"])
        
        top_idx = np.argmax(probs)
        confidence = float(probs[top_idx])
        raw_emotion = labels[top_idx] if len(labels) > top_idx else "neutral"
        
        mapped_emotion = map_emotion_label(raw_emotion)
        emoji = EMOJI_MAP.get(mapped_emotion, "😐")
        
        if confidence < 0.6:
            return "neutral", 0.0, "😐"
        
        return mapped_emotion, confidence, emoji
        
    except Exception as e:
        logger.error(f"Emotion detection error: {str(e)}")
        return "neutral", 0.0, "😐"


@app.post("/transcribe", response_model=TranscriptionResult)
async def transcribe(file: UploadFile = File(...)):
    tmp_dir = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(__file__)))
    try:
        ext = os.path.splitext(file.filename)[1].lower()
        in_path = os.path.join(tmp_dir, f"input{ext or '.wav'}")
        with open(in_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Ensure file is readable/sane: convert to WAV 16k mono using soundfile if possible
        # We'll read file and re-save as 16 kHz WAV mono for SER and for Whisper flexible input.
        data, sr = sf.read(in_path, always_2d=False)
        # If stereo, average channels
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        # Resample to 16000 if needed (use simple numpy interpolation)
        target_sr = 16000
        if sr != target_sr:
            duration = data.shape[0] / sr
            new_len = int(duration * target_sr)
            data = np.interp(np.linspace(0, len(data), new_len, endpoint=False),
                             np.arange(len(data)), data).astype(np.float32)

        wav_path = os.path.join(tmp_dir, "audio_16k.wav")
        sf.write(wav_path, data, target_sr, subtype="PCM_16")

        # Get relative path for SpeechBrain if it has issues with absolute paths
        relative_wav_path = os.path.relpath(wav_path, os.getcwd())

        # 1) Run Whisper model: transcribe and translate to English
        # Use task="translate" to produce english output even if input is in another language.
        segments, info = whisper_model.transcribe(wav_path, beam_size=5, language=None, task="translate")
        # segments is an iterator of Segment objects (start, end, text)
        transcript_en = " ".join([seg.text.strip() for seg in segments]).strip()

        # Also run a second pass to get the source language detection from `info`
        detected_lang = info.language  # e.g., 'es' or 'en'
        # NOTE: faster-whisper returns `info.language` as language code

        # 2) Optionally also run a plain transcription in source language (non-translate)
        # to get the original transcript; some models can return source text by using task="transcribe"
        segments_src, info_src = whisper_model.transcribe(wav_path, beam_size=5, language=None, task="transcribe")
        transcript_src = " ".join([seg.text.strip() for seg in segments_src]).strip()

        # 3) Emotion recognition via SpeechBrain
        # The classifier expects 16k wav file path (mono)
        # Using classifier.classify_file returns a dict / tensor depending on implementation.
        # We'll call `ser.classify_file` which returns a tuple (scores, index) in many versions.
        try:
            # Debug: Check what modules are available
            logger.info(f"Available SpeechBrain modules: {list(ser.mods.keys())}")
            
            # Load audio file as a torchaudio tensor
            wav_tensor, sample_rate_tensor = torchaudio.load(wav_path)
            # SpeechBrain expects mono audio, so convert if necessary
            if wav_tensor.shape[0] > 1: # if stereo
                wav_tensor = wav_tensor.mean(dim=0, keepdim=True)
            
            # SpeechBrain expects [batch, time], so ensure correct shape
            if wav_tensor.ndim == 1: # if mono, add batch dimension
                wav_tensor = wav_tensor.unsqueeze(0)
            
            # Resample if necessary (SpeechBrain expects 16kHz)
            if sample_rate_tensor != 16000:
                resampler = torchaudio.transforms.Resample(orig_freq=sample_rate_tensor, new_freq=16000)
                wav_tensor = resampler(wav_tensor)

            # Calculate wav_lens (relative length for SpeechBrain)
            # SpeechBrain expects relative lengths in [0,1]; our single clip is full-length
            wav_lens = torch.tensor([1.0])
            
            # Use the available modules directly based on debug output
            # The model has: wav2vec2, output_mlp, avg_pool
            # We'll manually implement the pipeline:
            
            # 1. Extract features using wav2vec2
            features = ser.mods.wav2vec2(wav_tensor)
            
            # 2. Apply average pooling
            pooled = ser.mods.avg_pool(features, wav_lens)
            
            # 3. Pass through the output MLP
            logits = ser.mods.output_mlp(pooled)
            
            # 4. Get probabilities
            probs = torch.softmax(logits, dim=-1)
            
            # Debug: Check tensor shapes
            logger.info(f"Logits shape: {logits.shape}, Probs shape: {probs.shape}")
            
            # 5. Get the predicted class
            top_idx = torch.argmax(probs, dim=-1)
            confidence = float(probs.squeeze()[top_idx.item()])
            
            # Get the label from the model's label encoder
            labels = ser.hparams.label_encoder.decode_torch(top_idx)
            raw_emotion = labels[0] if labels else "neutral"
            
            logger.info(f"Raw emotion: {raw_emotion}, Confidence: {confidence}")
            
            # Ensure raw_emotion is a string, not a list
            if isinstance(raw_emotion, list):
                raw_emotion = raw_emotion[0] if raw_emotion else "neutral"
            # Normalize common abbreviations from the model
            abbrev_map = {"neu":"neutral","ang":"angry","hap":"happy","sad":"sad","fea":"fear"}
            raw_emotion = abbrev_map.get(raw_emotion.lower(), raw_emotion)
            
            mapped_emotion = map_emotion_label(raw_emotion)
            # Constrain to only fear, anger, or shock
            if mapped_emotion in ("surprised", "shock"):
                final_emotion = "shock"
            elif mapped_emotion in ("angry", "anger", "disgust", "frustrated"):
                final_emotion = "anger"
            elif mapped_emotion in ("fear", "cry", "sad"):
                final_emotion = "fear"
            else:
                final_emotion = "shock"
            emoji = EMOJI_MAP.get(final_emotion, "😲")
            
            result = TranscriptionResult(
                source_language=detected_lang,
                transcript_original=transcript_src,
                transcript_en=transcript_en,
                emotion=final_emotion,
                emotion_confidence=confidence,
                emoji=emoji
            )
            return result
            
        except Exception as e:
            logger.error(f"SpeechBrain classification failed: {str(e)}", exc_info=True)
            # Graceful fallback: return neutral emotion while still delivering transcripts
            result = TranscriptionResult(
                source_language=detected_lang,
                transcript_original=transcript_src,
                transcript_en=transcript_en,
                emotion="shock",
                emotion_confidence=0.0,
                emoji=EMOJI_MAP.get("shock", "😲")
            )
            return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing failed: {str(e)}", exc_info=True)
        raise HTTPException(500, f"Processing error: {str(e)}")
    finally:
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception as e:
            logger.warning(f"Failed to clean temp dir: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "models_loaded": True}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)