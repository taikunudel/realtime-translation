import os
import re
import warnings
import signal
import sys
import threading
import time
from datetime import datetime
from openai import OpenAI

# Try to suppress warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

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

# Global variables for recording management
recordings_folder = "recordings"
transcription_history = []
blink_running = True
last_output_type = None  # Track if last output was english or chinese
ANSI_CYAN = "\033[96m"
ANSI_RESET = "\033[0m"

# Context-aware translation configuration/state
context_summary = ""
context_model = os.getenv("CONTEXT_MODEL", "gpt-4o-mini")
context_enabled = os.getenv("CONTEXT_ENABLE", "1") != "0"
context_update_interval_sec = float(os.getenv("CONTEXT_UPDATE_INTERVAL_SEC", "30"))
context_history_size = int(os.getenv("CONTEXT_HISTORY_SIZE", "10"))
_next_context_update_ts = 0.0

# API logging (enabled by default)
api_log_enabled = os.getenv("API_LOG", "1") != "0"
api_log_chunks = os.getenv("API_LOG_CHUNKS", "0") != "0"  # per-chunk streaming logs
api_log_stderr = os.getenv("API_LOG_STDERR", "0") != "0"  # print logs to stderr
api_log_file = None
api_log_file_current = None

def init_api_logger():
    global api_log_file, api_log_file_current
    if not api_log_enabled:
        return
    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        api_log_file = os.path.join(recordings_folder, f"api_calls_{ts}.log")
        api_log_file_current = os.path.join(recordings_folder, "api_calls_current.log")
        with open(api_log_file, 'w', encoding='utf-8') as f:
            f.write(f"API Call Log - Session started {datetime.now().isoformat()}\n")
        # Truncate current log for this session
        with open(api_log_file_current, 'w', encoding='utf-8') as f:
            f.write(f"API Call Log (current) - Session started {datetime.now().isoformat()}\n")
    except Exception:
        api_log_file = None
        api_log_file_current = None

def log_api(message: str):
    if not api_log_enabled:
        return
    timestamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    line = f"[{timestamp}] {message}"
    if api_log_stderr:
        try:
            print(line, file=sys.stderr, flush=True)
        except Exception:
            pass
    try:
        if api_log_file:
            with open(api_log_file, 'a', encoding='utf-8') as f:
                f.write(line + "\n")
        if api_log_file_current:
            with open(api_log_file_current, 'a', encoding='utf-8') as f:
                f.write(line + "\n")
    except Exception:
        pass

def call_openai_chat_once(system_prompt: str, user_content: str, model: str, stream: bool = False) -> str:
    """Call OpenAI chat.completions once, then log full request/response."""
    if client is None:
        raise RuntimeError("OpenAI client not initialized")

    content_out = ""
    error_text = None
    try:
        if stream:
            response_stream = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                stream=True,
            )
            for chunk in response_stream:
                if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                    content_out += chunk.choices[0].delta.content
        else:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                stream=False,
            )
            if resp and resp.choices and resp.choices[0].message and resp.choices[0].message.content:
                content_out = resp.choices[0].message.content
            else:
                content_out = ""
    except Exception as e:
        error_text = f"{type(e).__name__}: {e}"
        raise
    finally:
        # Log after the API call completes (or fails)
        if error_text is None:
            log_api(f"OPENAI chat.completions.create done | model={model} stream={stream} resp_chars={len(content_out)}")
        else:
            log_api(f"OPENAI chat.completions.create error | model={model} stream={stream} {error_text}")

    return content_out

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
            f.write(f"Session ended: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            
            for i, entry in enumerate(transcription_history, 1):
                f.write(f"Entry {i}:\n")
                f.write(f"\nEN: {entry['original']}\n")
                f.write(f"\nZH: {entry['chinese']}\n")
        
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
    save_transcription_history()
    print("👋 Goodbye!")
    sys.exit(0)

def process_text_input(text):
    """Process text input for translation - simulates what would happen with speech input"""
    global last_output_type
    
    if text.strip():  # Only process non-empty text
        # Print English text
        if last_output_type == "english":
            # Consecutive English - append to same line with space
            print(f"{ANSI_CYAN} {text}", end="", flush=True)
        else:
            # Start new English line
            print(f"{ANSI_CYAN}{text}", end="", flush=True)
        
        # Start translation process
        translation = ""
        
        try:
            # Build dynamic translator instruction with context, if available
            base_instruction = (
                "You are a translator. Translate the following text to Chinese (Simplified). "
                "Only provide the translation, no explanations."
            )
            if context_enabled and context_summary:
                base_instruction += (
                    f" Context: {context_summary}. Use domain-appropriate terminology; "
                    "preserve well-known technical terms in English if customary."
                )

            if client is None:
                raise RuntimeError("OpenAI client not initialized")

            # Use the simple wrapper to call and log
            log_api(f"DEBUG: About to call OpenAI for translation, last_output_type='{last_output_type}'")
            translation = call_openai_chat_once(
                system_prompt=base_instruction,
                user_content=text,
                model="gpt-4o-mini",
                stream=True,
            )
            
            translation_clean = normalize_single_line(translation)
            
            # Print Chinese translation
            if last_output_type == "chinese":
                # Consecutive Chinese translations - append to same line with space
                print(f" {translation_clean}")
                log_api(f"DEBUG: Consecutive Chinese - appended to same line")
            else:
                # First Chinese after English - start new line
                print(f"\n{ANSI_RESET}{translation_clean}")
                log_api(f"DEBUG: New Chinese line - last_output_type was '{last_output_type}'")
            
            last_output_type = "chinese"
            
        except Exception as e:
            log_api(f"OPENAI chat.completions.create error | {type(e).__name__}: {e}")
            translation = f"[Translation failed: {e}]"
            translation_clean = normalize_single_line(translation)
            if last_output_type == "chinese":
                print(f" {translation_clean}")
                log_api(f"DEBUG: Error case - consecutive Chinese - appended to same line")
            else:
                print(f"\n{ANSI_RESET}{translation_clean}")
                log_api(f"DEBUG: Error case - new Chinese line - last_output_type was '{last_output_type}'")
            last_output_type = "chinese"
        
        # Store in history for saving later
        transcription_history.append({
            'original': text,
            'chinese': normalize_single_line(translation)
        })

def text_input_mode():
    """Text input mode for testing - user types text to be translated"""
    print("\n" + "="*50)
    print("TEXT INPUT MODE (for testing without microphone)")
    print("Type English text and press Enter to translate to Chinese")
    print("Type 'quit' or 'exit' to stop")
    print("="*50)
    
    try:
        while True:
            try:
                text = input(f"\n{ANSI_CYAN}English: {ANSI_RESET}")
                if text.lower() in ['quit', 'exit', 'q']:
                    break
                if text.strip():
                    process_text_input(text)
            except EOFError:
                break
            except KeyboardInterrupt:
                break
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    # Set up signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)
    
    # Check if OpenAI API key is available
    if not api_key:
        print("❌ Error: OpenAI API key not found!")
        print("\nTo set up your API key, choose one of these options:")
        print("\nOption 1 - Environment variable:")
        print("set OPENAI_API_KEY=your-api-key-here")
        print("\nOption 2 - Config file:")
        print("Create a file named 'openai_config.txt' with your API key on the first line")
        print("\nGet your API key from: https://platform.openai.com/api-keys")
        exit(1)
    
    # Create recordings folder
    create_recordings_folder()
    init_api_logger()
    
    # Test log entry to verify logging is working
    log_api("STT program started - logging initialized")
    
    print("Real-time Speech-to-Text with Chinese Translation (Windows Version)")
    print("🔧 Note: This is a text-input version since audio setup requires additional configuration")
    
    # Start blinking icon thread
    blink_thread = threading.Thread(target=blink_icon, daemon=True)
    blink_thread.start()
    
    # Start text input mode instead of audio
    try:
        text_input_mode()
    except KeyboardInterrupt:
        print("\n👋 Stopping real-time translation...")
        save_transcription_history()
    except Exception as e:
        blink_running = False
        print(f"❌ Error: {e}")
        save_transcription_history()
    
    # Clean shutdown
    blink_running = False
    save_transcription_history()
