#Kurulum
!pip install chatterbox-tts --no-deps
!pip install torch torchaudio encodec conformer s3tokenizer perth soundfile \
    safetensors transformers==4.46.3 huggingface_hub tokenizers \
    pykakasi pyloudnorm resemble-perth spacy-pkuseg
print("✅ Kurulum tamam!")


#Ses Klonlama ile Türkçe Üretim
import torchaudio as ta
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from IPython.display import Audio

# Modeli yükle
multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")

# Metni ve ses dosyasını değiştir
wav = multilingual_model.generate(
    "Olive 811 Tek Bahçe Domat, soframızın vazgeçilmezi.",
    language_id="tr",
    audio_prompt_path="/content/sample_data/ses.mp3"
)
ta.save("olive811.wav", wav, multilingual_model.sr)
Audio("olive811.wav")