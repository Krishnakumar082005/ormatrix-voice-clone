import io
import os
import tempfile
import subprocess
from fastapi import FastAPI, File, Form, UploadFile, WebSocket, HTTPException
from fastapi.responses import Response
import torch

app = FastAPI(title="ORMATRIX Self-Hosted Voice Cloning Engine", version="1.0.0")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def convert_to_wav_16k(input_bytes: bytes, suffix: str = ".webm") -> str:
    """Normalize uploaded audio to mono 16kHz WAV using ffmpeg without modifying originals."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as src:
        src.write(input_bytes)
        src_path = src.name
    wav_path = src_path + "_16k.wav"
    cmd = ["ffmpeg", "-y", "-i", src_path, "-ac", "1", "-ar", "16000", wav_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.unlink(src_path)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {proc.stderr.decode(errors='ignore')}")
    return wav_path


@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "cuda": torch.cuda.is_available()}


@app.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    language: str = Form("ta"),
    reference_audio: UploadFile = File(...),
):
    """
    Zero-shot voice cloning synthesis endpoint.
    Receives text, language (ta/en/tanglish/hi), and user's reference_audio,
    and returns cloned WAV bytes.
    """
    raw_bytes = await reference_audio.read()
    if len(raw_bytes) < 1024:
        raise HTTPException(status_code=400, detail="Reference audio too small")

    ext = os.path.splitext(reference_audio.filename or "ref.wav")[1] or ".wav"
    ref_wav = convert_to_wav_16k(raw_bytes, suffix=ext)
    try:
        # OpenVoice V2 + Base TTS (MeloTTS for EN/ZH/ES/FR/JA/KO, MMS-TTS-Tam for Tamil)
        # Ensure weights are downloaded locally per README.md before running.
        from openvoice import se_extractor
        from openvoice.api import ToneColorConverter

        ckpt_converter = os.environ.get("OPENVOICE_CKPT_DIR", "./checkpoints_v2/converter")
        if not os.path.isdir(ckpt_converter):
            raise HTTPException(
                status_code=503,
                detail=f"OpenVoice V2 checkpoints not found at {ckpt_converter}. Follow voice_clone_server/README.md."
            )

        converter = ToneColorConverter(f"{ckpt_converter}/config.json", device=DEVICE)
        converter.load_ckpt(f"{ckpt_converter}/checkpoint.pth")
        target_se, _ = se_extractor.get_se(ref_wav, converter, vad=True)

        base_wav = ref_wav + "_base.wav"
        out_wav = ref_wav + "_cloned.wav"

        if language.lower() in ("ta", "tamil", "tanglish"):
            from transformers import VitsModel, AutoTokenizer
            import scipy.io.wavfile as wavfile

            model_id = os.environ.get("TAMIL_TTS_MODEL", "facebook/mms-tts-tam")
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            tts_model = VitsModel.from_pretrained(model_id).to(DEVICE)
            inputs = tokenizer(text, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                waveform = tts_model(**inputs).waveform[0].cpu().numpy()
            wavfile.write(base_wav, rate=tts_model.config.sampling_rate, data=waveform)
        else:
            from melo.api import TTS
            tts = TTS(language="EN", device=DEVICE)
            speaker_ids = tts.hps.data.spk2id
            tts.tts_to_file(text, list(speaker_ids.values())[0], base_wav, speed=1.0)

        source_se, _ = se_extractor.get_se(base_wav, converter, vad=False)
        converter.convert(
            audio_src_path=base_wav,
            src_se=source_se,
            tgt_se=target_se,
            output_path=out_wav,
            message="@OrmatrixVoiceClone",
        )

        with open(out_wav, "rb") as f:
            wav_bytes = f.read()
        for p in (base_wav, out_wav):
            if os.path.exists(p):
                os.unlink(p)
        return Response(content=wav_bytes, media_type="audio/wav")
    finally:
        if os.path.exists(ref_wav):
            os.unlink(ref_wav)


@app.websocket("/ws/synthesize")
async def ws_synthesize(websocket: WebSocket):
    await websocket.accept()
    await websocket.send_json({"status": "connected", "device": DEVICE})
    await websocket.close()
