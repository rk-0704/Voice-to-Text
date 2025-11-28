from speechbrain.inference import EncoderClassifier

# Load pretrained emotion recognition model
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
    savedir="pretrained_models/emotion_rec"
)

print("✅ SpeechBrain model loaded successfully!")
