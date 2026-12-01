# ORMATRIX Self-Hosted Voice Cloning Inference Server

Because GoDaddy PHP shared hosting cannot run PyTorch/CUDA neural models, deploy this standalone **FastAPI + PyTorch** service on a VPS/Docker/local GPU machine and point GoDaddy PHP to it via `VOICE_CLONE_ENGINE_URL`.

## Verified Open-Source Licenses (Commercial Use Permitted)
- **OpenVoice V2** (MyShell AI): **MIT License** (code & weights).
- **MeloTTS** (MyShell AI): **MIT License** (English/multilingual base).
- **facebook/mms-tts-tam** (Meta MMS Tamil): **CC-BY-NC 4.0** for MMS weights — *Note: if strict commercial license is required for Tamil base TTS, swap `TAMIL_TTS_MODEL` to an MIT/Apache-2.0 Tamil TTS checkpoint before commercial launch.*

## Installation & Run
```bash
python -m venv venv
# Windows: venv\Scripts\activate | Linux: source venv/bin/activate
pip install -r requirements.txt
# Download OpenVoice V2 checkpoints into ./checkpoints_v2/converter
uvicorn app:app --host 0.0.0.0 --port 8001
```

## GoDaddy PHP Integration
Set environment variable on your PHP hosting (`.htaccess` `SetEnv VOICE_CLONE_ENGINE_URL https://your-inference-server` or cPanel PHP env):
- `VOICE_CLONE_ENGINE_URL=https://your-gpu-or-vps-server:8001`
