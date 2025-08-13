import os
import re
import warnings
import signal
import sys
import threading
import time
from datetime import datetime
from RealtimeSTT import AudioToTextRecorder
from openai import OpenAI

def load_api_key():
    """Load OpenAI API key from environment variable or config file"""
    # First try environment variable
    api_key = os.getenv('OPENAI_API_KEY')
    if api_key:
        return api_key
    
    # Try to load from config file
    config_file = 'openai_config.txt'
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                api_key = f.read().strip()
                if api_key and not api_key.startswith('#'):
                    return api_key
        except Exception as e:
            print(f"Error reading config file: {e}")
    
    return None

# Initialize OpenAI client
api_key = load_api_key()
if api_key:
    client = OpenAI(api_key=api_key)
else:
    client = None

# Suppress noisy RuntimeWarnings from faster_whisper during silence/initialization
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    module=r".*faster_whisper\.feature_extractor"
)

# Global variables for recording management
recorder = None
recordings_folder = "recordings"
transcription_history = []
blink_running = True
last_output_type = None  # Track if last output was english or chinese
ANSI_CYAN = "\033[96m"
ANSI_RESET = "\033[0m"

def normalize_single_line(text: str) -> str:
    """Collapse all newlines and excessive whitespace into single spaces."""
    if not text:
        return ""
    # Replace any CR/LF combinations with a single space
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse multiple spaces/tabs into a single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def create_recordings_folder():
    """Create the recordings folder if it doesn't exist"""
    if not os.path.exists(recordings_folder):
        os.makedirs(recordings_folder)
        print(f"📁 Created recordings folder: {recordings_folder}")

def save_transcription_history():
    """Save the transcription history to a timestamped file"""
    if not transcription_history:
        print("📝 No transcriptions to save")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"transcription_{timestamp}.txt"
    filepath = os.path.join(recordings_folder, filename)
    
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("Real-time Speech-to-Text Transcription History\n")
            # f.write("=" * 50 + "\n")
            f.write(f"Session ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            # f.write("=" * 50 + "\n\n")
            
            for i, entry in enumerate(transcription_history, 1):
                f.write(f"Entry {i}:\n")
                f.write(f"\nEN: {entry['original']}\n")
                f.write(f"\nZH: {entry['chinese']}\n")
                # f.write("-" * 50 + "\n\n")
        
        print(f"💾 Transcription history saved to: {filepath}")
        print(f"📊 Total entries saved: {len(transcription_history)}")
        
    except Exception as e:
        print(f"❌ Error saving transcription history: {e}")

def blink_icon():
    """Background thread function to show blinking icon in terminal title"""
    icons = ["●", "○"]
    i = 0
    
    while blink_running:
        try:
            # Update terminal title with blinking icon
            sys.stdout.write(f"\033]0;🎙️ {icons[i]} Real-time STT Recording\007")
            sys.stdout.flush()
            time.sleep(0.5)
            i = (i + 1) % len(icons)
        except:
            break

def signal_handler(signum, frame):
    """Handle Ctrl+C to gracefully shutdown and save recordings"""
    global blink_running
    blink_running = False
    
    print("\n🛑 Interrupt signal received. Saving recordings and shutting down...")
    
    if recorder:
        try:
            recorder.shutdown()
        except:
            pass
    
    save_transcription_history()
    print("👋 Goodbye!")
    sys.exit(0)

def process_final_text(text):
    """Process the final complete transcription after speech ends"""
    global last_output_type
    
    if text.strip():  # Only process non-empty text
        # Check if this is consecutive English text
        if last_output_type == "english":
            # Append to the same line (color already active from previous English print)
            print(" " + text, end="", flush=True)
        else:
            # Start a new line
            # Enable cyan color for English output
            print(f"{ANSI_CYAN}{text}", end="", flush=True)
        
        last_output_type = "english"
        
        # Start translation process
        translation = ""
        
        try:
            stream = client.chat.completions.create(
                model="gpt-5-nano-2025-08-07",
                messages=[
                    {"role": "system", "content": "You are a translator. Translate the following text to Chinese (Simplified). Only provide the translation, no explanations."},
                    {"role": "user", "content": text}
                ],
                stream=True,
            )
            
            # Collect translation
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    translation += content
            
            translation_clean = normalize_single_line(translation)
            # Check if this is consecutive Chinese text
            if last_output_type == "chinese":
                # Append to the same line
                print(" " + translation_clean)
            else:
                # Start a new line
                # Reset color before Chinese output and print without emoji
                print(f"\n{ANSI_RESET}{translation_clean}")
            
            last_output_type = "chinese"
            
        except Exception as e:
            translation = f"[Translation failed: {e}]"
            translation_clean = normalize_single_line(translation)
            if last_output_type == "chinese":
                print(" " + translation_clean)
            else:
                print(f"\n{ANSI_RESET}{translation_clean}")
            last_output_type = "chinese"
        
        # Store in history for saving later
        transcription_history.append({
            'original': text,
            'chinese': normalize_single_line(translation)
        })

if __name__ == "__main__":
    # Set up signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)
    
    # Check if OpenAI API key is available
    if not api_key:
        print("❌ Error: OpenAI API key not found!")
        print("\nTo set up your API key, choose one of these options:")
        print("\nOption 1 - Environment variable:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        print("\nOption 2 - Config file:")
        print("Create a file named 'openai_config.txt' with your API key on the first line")
        print("\nGet your API key from: https://platform.openai.com/api-keys")
        exit(1)
    
    # Create recordings folder
    create_recordings_folder()
    
    print("Real-time Speech-to-Text with Chinese Translation")
    print("Start speaking when you're ready")
    print("Press Ctrl+C to save recordings and exit")
    # print("=" * 50)
    
    # Start blinking icon thread
    blink_thread = threading.Thread(target=blink_icon, daemon=True)
    blink_thread.start()
    
    # Clean simple transcription - no live updates to avoid mess
    recorder = AudioToTextRecorder(
        model="tiny.en",
        language="en",
        use_microphone=True,
        # realtime_batch_size=16,
        silero_sensitivity=0.5,
        silero_use_onnx=True,
        silero_deactivity_detection=True,
        spinner=False,
        compute_type="int8",
        enable_realtime_transcription=False,  
        post_speech_silence_duration=0.15
    )

    try:
        while True:
            # Process final complete transcription
            recorder.text(process_final_text)
            
    except KeyboardInterrupt:
        # This should be handled by signal_handler, but just in case
        blink_running = True
        print("\n👋 Stopping real-time translation...")
        save_transcription_history()
    except Exception as e:
        blink_running = False
        print(f"❌ Error: {e}")
        save_transcription_history()
