import os
import re
import warnings
import signal
import sys
import threading
import time
from datetime import datetime
import argparse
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
english_line_open = False  # Track if we are appending to the current English line
chinese_line_open = False  # Track if we are appending to the current Chinese line
english_rec_durations = []  # Seconds per English recognition (finalized segment)
translation_durations = []  # Seconds per translation request-response
recognition_start_ts = 0.0  # Timestamp set just before waiting for next final English
wait_nextline_seconds = float(os.getenv("WAIT_NEXTLINE", "2"))  # Wait before starting new English after Chinese

# Context-aware translation configuration/state
context_summary = ""
context_model = os.getenv("CONTEXT_MODEL", "gpt-5-nano-2025-08-07")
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

def log_api_raw(text: str):
    """Append raw text to API log files without timestamp (file-only)."""
    if not api_log_enabled:
        return
    try:
        if api_log_file:
            with open(api_log_file, 'a', encoding='utf-8') as f:
                f.write(text)
                if not text.endswith("\n"):
                    f.write("\n")
        if api_log_file_current:
            with open(api_log_file_current, 'a', encoding='utf-8') as f:
                f.write(text)
                if not text.endswith("\n"):
                    f.write("\n")
    except Exception:
        pass

def call_openai_chat_once(system_prompt: str, user_content: str, model: str, stream: bool = False, record_metric: bool = False) -> str:
    """Call OpenAI chat.completions once, then log full request/response.

    Returns the full response content (aggregated if streaming).
    """
    if client is None:
        raise RuntimeError("OpenAI client not initialized")

    content_out = ""
    error_text = None
    t0 = time.time()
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
        log_api_raw("--- REQUEST ---")
        log_api_raw(f"SYSTEM:\n{system_prompt}")
        log_api_raw(f"USER:\n{user_content}")
        if error_text is None:
            log_api_raw("RESPONSE:")
            log_api_raw(content_out)
            log_api(
                f"OPENAI chat.completions.create done | model={model} stream={stream} resp_chars={len(content_out)}"
            )
            # Debug: Log the response content for debugging
            log_api(f"DEBUG: API call successful, response length: {len(content_out)}")
        else:
            log_api_raw("RESPONSE ERROR:")
            log_api_raw(error_text)
            log_api(
                f"OPENAI chat.completions.create error | model={model} stream={stream} {error_text}"
            )
        # Timing: only count translation calls, not context
        if record_metric:
            try:
                translation_durations.append(max(0.0, time.time() - t0))
            except Exception:
                pass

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
    # Print simple performance stats
    try:
        if english_rec_durations:
            avg_en = sum(english_rec_durations) / max(1, len(english_rec_durations))
        else:
            avg_en = 0.0
        if translation_durations:
            avg_tr = sum(translation_durations) / max(1, len(translation_durations))
        else:
            avg_tr = 0.0
        print(f"\n📈 Average English recognition time: {avg_en:.2f}s over {len(english_rec_durations)} segments")
        print(f"📈 Average translation latency: {avg_tr:.2f}s over {len(translation_durations)} requests")
    except Exception:
        pass
    print("👋 Goodbye!")
    sys.exit(0)

def process_final_text(text):
    """Process the final complete transcription after speech ends"""
    global last_output_type, english_line_open, chinese_line_open
    
    if text.strip():  # Only process non-empty text
        # Recognition timing: measure time from when we began waiting for this final segment
        try:
            if recognition_start_ts > 0:
                english_rec_durations.append(max(0.0, time.time() - recognition_start_ts))
        except Exception:
            pass

        # Print English text
        # If Chinese line was open, close it first
        if chinese_line_open:
            time.sleep(wait_nextline_seconds)
            print()
            chinese_line_open = False
        # Append to existing English line or start a new one
        if english_line_open:
            print(f"{ANSI_CYAN} {text}", end="", flush=True)
        else:
            print(f"{ANSI_CYAN}{text}", end="", flush=True)
            english_line_open = True
        last_output_type = "english"
        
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
                model="gpt-5-nano-2025-08-07",
                stream=True,
                record_metric=True,
            )
            
            translation_clean = normalize_single_line(translation)
            log_api_raw("TRANSLATE CLEAN OUTPUT:")
            log_api_raw(translation_clean)
            
            # Print Chinese following the rules
            # If we had an English line open, break to the Chinese line
            if english_line_open:
                print()
                english_line_open = False
            # Append to existing Chinese line or start a new one
            if chinese_line_open:
                print(f" {translation_clean}", end="", flush=True)
                log_api(f"DEBUG: Consecutive Chinese - appended to same line")
            else:
                print(f"{ANSI_RESET}{translation_clean}", end="", flush=True)
                chinese_line_open = True
                log_api(f"DEBUG: New Chinese line started")
            last_output_type = "chinese"
            
        except Exception as e:
            log_api(f"OPENAI chat.completions.create error | {type(e).__name__}: {e}")
            translation = f"[Translation failed: {e}]"
            translation_clean = normalize_single_line(translation)
            log_api_raw("TRANSLATE ERROR OUTPUT:")
            log_api_raw(translation)
            # Error case: follow same rules
            if english_line_open:
                print()
                english_line_open = False
            if chinese_line_open:
                print(f" {translation_clean}", end="", flush=True)
            else:
                print(f"{ANSI_RESET}{translation_clean}", end="", flush=True)
                chinese_line_open = True
            last_output_type = "chinese"
        
        # Store in history for saving later
        transcription_history.append({
            'original': text,
            'chinese': normalize_single_line(translation)
        })

        # Update situation context periodically
        try:
            maybe_update_context()
        except Exception as _e:
            pass


def build_context_input() -> str:
    """Build a compact input from recent history for the context model."""
    if not transcription_history:
        return ""
    recent = transcription_history[-context_history_size:]
    lines = []
    for item in recent:
        en = normalize_single_line(item.get('original', ''))
        zh = normalize_single_line(item.get('chinese', ''))
        if en:
            lines.append(f"EN: {en}")
        if zh:
            lines.append(f"ZH: {zh}")
    return "\n".join(lines)


def maybe_update_context():
    """Summarize recent conversation into a one-line context and cache it."""
    global context_summary, _next_context_update_ts
    if not context_enabled:
        log_api("CONTEXT: skip (disabled)")
        return
    if client is None:
        log_api("CONTEXT: skip (client not initialized)")
        return
    now = time.time()
    if now < _next_context_update_ts:
        remaining = int(_next_context_update_ts - now)
        log_api(f"CONTEXT: skip (interval not elapsed, {remaining}s left)")
        return
    if len(transcription_history) < 2:
        log_api("CONTEXT: skip (insufficient history)")
        return

    convo = build_context_input()
    if not convo:
        log_api("CONTEXT: skip (empty convo)")
        return

    sys_prompt = (
        "You are a domain and intent classifier. Given bilingual conversation snippets (EN and ZH), "
        "return ONE short sentence that describes the user's current topic/domain, intent, and relevant context. "
        "Examples: 'User is discussing computer science using Python for data analysis', "
        "'Casual conversation about travel planning to Japan', 'Customer support about account billing issues'. "
        "Do not include extra commentary."
    )

    # Log full context prompt and input
    log_api_raw("--- CONTEXT REQUEST ---")
    log_api_raw(f"SYSTEM:\n{sys_prompt}")
    log_api_raw(f"INPUT:\n{convo}")
    log_api(
        f"OPENAI chat.completions.create start | context model={context_model} stream=False input_chars={len(convo)}"
    )
    summary = call_openai_chat_once(
        system_prompt=sys_prompt,
        user_content=convo,
        model=context_model,
        stream=False,
    ).strip()
    log_api_raw("CONTEXT SUMMARY:")
    log_api_raw(summary)
    if summary:
        context_summary = normalize_single_line(summary)
        _next_context_update_ts = now + context_update_interval_sec
        # Show updated context on a new line only if explicitly enabled
        if os.getenv("CONTEXT_SHOW", "0") != "0":
            print(f"\n{ANSI_RESET}Context: {context_summary}")


def get_available_en_recognizers():
    """Return supported English-only recognizer model identifiers."""
    # These are the common English-only Whisper models supported by faster-whisper
    return [
        "tiny.en",
        "base.en",
        "small.en",
        "medium.en",
    ]


def parse_args():
    """Parse CLI arguments for runtime configuration."""
    parser = argparse.ArgumentParser(
        description="Real-time Speech-to-Text with Chinese Translation (Windows-compatible)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    en_choices = get_available_en_recognizers()
    default_en = os.getenv("EN_RECOGNIZER", "tiny.en")
    parser.add_argument(
        "--en_recognizer",
        choices=en_choices,
        default=default_en if default_en in en_choices else "tiny.en",
        help=f"English recognizer model. Choices: {', '.join(en_choices)}",
    )
    parser.add_argument(
        "--wait_nextline",
        type=float,
        default=float(os.getenv("WAIT_NEXTLINE", "2")),
        help="Seconds to wait before starting a new English line after a finished Chinese line",
    )
    return parser.parse_args()

if __name__ == "__main__":
    # Set up signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)
    args = parse_args()
    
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
    
    # Print GPU/CUDA information
    try:
        import torch
        print("🔧 GPU/CUDA Information:")
        print(f"   CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   GPU Count: {torch.cuda.device_count()}")
            print(f"   Current GPU: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
        else:
            print("   Running on CPU")
        print()
    except ImportError:
        print("🔧 PyTorch not available for GPU detection\n")
    
    # Create recordings folder
    create_recordings_folder()
    init_api_logger()
    
    # Test log entry to verify logging is working
    log_api("STT program started - logging initialized")
    
    print("Real-time Speech-to-Text with Chinese Translation")
    print("Start speaking when you're ready")
    print("Press Ctrl+C to save recordings and exit")
    # print("=" * 50)
    
    # Start blinking icon thread
    blink_thread = threading.Thread(target=blink_icon, daemon=True)
    blink_thread.start()
    
    # Clean simple transcription - no live updates to avoid mess
    recorder = AudioToTextRecorder(
        model=args.en_recognizer,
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
            # Mark start time before waiting for next finalized English
            try:
                globals()['recognition_start_ts'] = time.time()
            except Exception:
                pass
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
