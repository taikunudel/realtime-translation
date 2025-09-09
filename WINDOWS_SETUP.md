# Windows Setup Guide for Real-time Translation

This branch contains Windows-specific adaptations for the real-time speech-to-text translation application.

## 🎯 What's Been Adapted

### ✅ Windows Compatibility
- **PyAudio installation**: Fixed Windows compilation issues
- **Python version compatibility**: Uses Python 3.8+ for better dependency support
- **CUDA support**: Optional GPU acceleration with PyTorch CUDA
- **Path handling**: Windows-compatible file paths
- **Dependencies**: Updated to compatible versions for Windows

### 🔧 Key Changes Made
1. **Modified `RealtimeSTT/requirements.txt`**:
   - Updated `faster-whisper` to compatible version
   - Fixed `scipy` version constraints
   - Updated `websockets` version

2. **Added `run_stt_windows.py`**:
   - Text-input fallback version for testing
   - Windows-compatible terminal handling
   - Maintains full translation functionality

## 🚀 Installation Instructions

### Prerequisites
- **Python 3.8+** (use `py` command)
- **Windows 10/11**
- **Optional**: NVIDIA GPU with CUDA drivers for acceleration

### Setup Steps

1. **Clone this repository**:
   ```powershell
   git clone https://github.com/taikunudel/realtime-translation.git
   cd realtime-translation
   git checkout windows-adaptation
   ```

2. **Install core dependencies**:
   ```powershell
   py -m pip install --upgrade pip
   py -m pip install openai
   ```

3. **Install audio dependencies**:
   ```powershell
   py -m pip install --only-binary=all PyAudio
   ```

4. **Install RealtimeSTT**:
   ```powershell
   cd RealtimeSTT
   py -m pip install torch torchaudio websockets soundfile openwakeword
   py -m pip install -e .
   ```

5. **For GPU acceleration** (optional):
   ```powershell
   py -m pip uninstall torch torchaudio -y
   py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
   ```

6. **Configure OpenAI API**:
   - Create `openai_config.txt` with your API key
   - Or set environment variable: `set OPENAI_API_KEY=your-key-here`

## 🎙️ Usage

### Real-time Audio Mode
```powershell
py run_stt.py
```
- Listens to microphone input
- Transcribes speech to text in real-time
- Translates English to Chinese automatically

### Text Input Mode (for testing)
```powershell
py run_stt_windows.py
```
- Type text for translation testing
- Same translation functionality without microphone

## 🔧 Troubleshooting

### PyAudio Installation Issues
- Ensure you use `--only-binary=all` flag
- If issues persist, try installing Visual C++ Build Tools

### CUDA Not Detected
- Verify NVIDIA drivers: `nvidia-smi`
- Install PyTorch CUDA version as shown above
- Check: `py -c "import torch; print(torch.cuda.is_available())"`

### Permission Issues
- Run PowerShell as Administrator if needed
- Consider enabling Windows Developer Mode for symlinks

## 📁 File Structure
```
realtime-translation/
├── run_stt.py              # Original real-time audio script
├── run_stt_windows.py      # Windows text-input version  
├── RealtimeSTT/            # Modified RealtimeSTT package
│   └── requirements.txt    # Updated dependencies
├── recordings/             # Saved transcriptions
├── openai_config.txt       # API key file (create this)
└── WINDOWS_SETUP.md        # This guide
```

## 🎉 Success Indicators
- ✅ Application starts without errors
- ✅ Microphone input detected
- ✅ Real-time transcription working
- ✅ Chinese translation appearing
- ✅ GPU acceleration (if enabled)

## 🔗 Original Repository
Based on: https://github.com/taikunudel/realtime-translation.git

## 📝 Notes
- Recordings are saved in `recordings/` folder
- API calls are logged for debugging
- Press Ctrl+C to save and exit gracefully
