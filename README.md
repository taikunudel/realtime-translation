# Real-time Translation

Real-time Speech-to-Text with Chinese Translation (Windows-compatible)

## Requirements

- **Python 3.8** or higher
- OpenAI API key

## Installation

1. Clone this repository:
```bash
git clone https://github.com/taikunudel/realtime-translation.git
cd realtime-translation
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your OpenAI API key:
   - Option 1: Environment variable
     ```bash
     export OPENAI_API_KEY='your-api-key-here'
     ```
   - Option 2: Create `openai_config.txt` with your API key on the first line

## Usage

Run the real-time translation:
```bash
python run_stt.py
```

Start the API log server (optional):
```bash
python api_log_server.py
```

## Features

- Real-time English speech-to-text
- Automatic Chinese translation
- Context-aware translation
- API call logging
- Windows-compatible

## Configuration

The application supports various environment variables for configuration:

- `OPENAI_API_KEY`: Your OpenAI API key
- `EN_RECOGNIZER`: English recognizer model (default: tiny.en)
- `WAIT_NEXTLINE`: Wait time before new English line (default: 2)
- `CONTEXT_ENABLE`: Enable context-aware translation (default: 1)
- `API_LOG`: Enable API logging (default: 1)
- `API_LOG_PORT`: API log server port (default: 8765)

## Files

- `run_stt.py`: Main application for real-time translation
- `api_log_server.py`: Web server for viewing API logs
- `RealtimeSTT/`: RealtimeSTT library directory
- `WINDOWS_SETUP.md`: Windows-specific setup instructions
