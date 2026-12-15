"""
🎬 Video Assistant - 100% Local
Transcribe y chatea con cualquier video usando Whisper.cpp + LM Studio
"""

import os
import re
import sys
import json
import time
import shutil
import tempfile
import subprocess
from pathlib import Path
from datetime import datetime
from openai import OpenAI

# ─────────────────────────────────────────────
# CONFIGURACIÓN - Ajusta según tu setup
# ─────────────────────────────────────────────
CONFIG = {
    "lmstudio_url": "http://localhost:1234/v1",
    "lmstudio_model": "local-model",          # LM Studio acepta cualquier string aquí
    "whisper_cli": r"C:\AI\whisper-bin-x64\Release\whisper-cli.exe",
    "whisper_model": r"C:\AI\whisper-bin-x64\Release\models\ggml-large-v3.bin",
    "whisper_language": "es",                 # es | en | auto
    "whisper_threads": 8,                     # threads CPU de apoyo
    "whisper_gpu_device": 0,                  # 0 = AMD RX 9060 XT (Vulkan)
    "context_limit": 80000,                   # caracteres máximos para el LLM
    "output_dir": "transcripciones",          # carpeta donde se guardan las transcripciones
}

# Sobrescribe CONFIG con config.json (junto al script) y variables de entorno
# VIDEO_ASSISTANT_<CLAVE>, p. ej. VIDEO_ASSISTANT_WHISPER_CLI.
def load_config():
    cfg_path = Path(__file__).with_name("config.json")
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                CONFIG.update({k: v for k, v in json.load(f).items() if k in CONFIG})
        except (OSError, ValueError) as e:
            print(f"⚠️  No se pudo leer config.json: {e}")
    for key, default in list(CONFIG.items()):
        env = os.environ.get(f"VIDEO_ASSISTANT_{key.upper()}")
        if env is not None:
            CONFIG[key] = type(default)(env)

load_config()

# ─────────────────────────────────────────────
# CLIENTE LM STUDIO
# ─────────────────────────────────────────────
client = OpenAI(
    base_url=CONFIG["lmstudio_url"],
    api_key="lm-studio"
)

# ─────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────
def print_separator(char="─", width=55):
    print(char * width)

def print_header():
    print_separator("═")
    print("  🎬  VIDEO ASSISTANT — 100% Local")
    print("  Whisper.cpp (Vulkan) + LM Studio")
    print_separator("═")

def step(icon, label, status="running"):
    """Imprime una línea de paso con estado"""
    symbols = {"running": "⏳", "done": "✅", "error": "❌", "info": "ℹ️ "}
    sym = symbols.get(status, "•")
    print(f"  {sym}  {icon}  {label}")

def section(title):
    """Encabezado de sección destacado"""
    print(f"\n{'─'*55}")
    print(f"  ▶  {title}")
    print(f"{'─'*55}")

def format_time(seconds):
    """Convierte segundos a formato legible"""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def strip_think(text):
    """Elimina los bloques <think>...</think> que emiten modelos como Qwen3"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^.*?</think>", "", text, flags=re.S)  # <think> abierto fuera del texto
    return text.strip()

def chunk_text(text, size):
    """Divide el texto en bloques de ~size caracteres cortando en saltos de línea/espacios"""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut
        chunks.append(text[start:end].strip())
        start = end
    return [c for c in chunks if c]

def stream_chat(messages):
    """Envía mensajes al LLM con streaming; imprime la respuesta sin bloques <think>"""
    response = client.chat.completions.create(
        model=CONFIG["lmstudio_model"], messages=messages, stream=True
    )
    raw, printed = "", 0
    for chunk in response:
        if not chunk.choices:
            continue
        piece = chunk.choices[0].delta.content
        if not piece:
            continue
        raw += piece
        # Mientras haya un <think> sin cerrar, no se imprime nada
        if "<think>" in raw and "</think>" not in raw:
            continue
        clean = strip_think(raw)
        if len(clean) > printed:
            print(clean[printed:], end="", flush=True)
            printed = len(clean)
    return strip_think(raw)

def save_transcript(text, video_path):
    """Guarda la transcripción en archivo .txt"""
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    video_name = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(CONFIG["output_dir"], f"{video_name}_{timestamp}.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    return output_path

def save_summary(summary, video_path):
    """Guarda el resumen en archivo .md"""
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    video_name = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(CONFIG["output_dir"], f"{video_name}_{timestamp}_resumen.md")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# Resumen: {video_name}\n\n")
        f.write(summary)
    return output_path

def load_existing_transcript():
    """Muestra transcripciones existentes para reutilizar"""
    if not os.path.exists(CONFIG["output_dir"]):
        return None
    
    files = [f for f in os.listdir(CONFIG["output_dir"]) if f.endswith(".txt")]
    if not files:
        return None
    
    print("\n📂 Transcripciones guardadas encontradas:")
    for i, f in enumerate(files, 1):
        size = os.path.getsize(os.path.join(CONFIG["output_dir"], f))
        print(f"  [{i}] {f} ({size//1024} KB)")
    print(f"  [0] Transcribir nuevo video")
    
    choice = input("\n¿Usar una existente? Número o Enter para nuevo: ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(files):
        path = os.path.join(CONFIG["output_dir"], files[int(choice)-1])
        with open(path, "r", encoding="utf-8") as f:
            return f.read(), path
    return None

# ─────────────────────────────────────────────
# CONVERSIÓN A WAV CON FFMPEG
# ─────────────────────────────────────────────
def convert_to_wav(video_path, wav_path):
    """Convierte el video a WAV 16kHz mono (requerido por Whisper.cpp)"""
    if shutil.which("ffmpeg") is None:
        step("FFmpeg", "No encontrado en el PATH (prueba: ffmpeg -version)", "error")
        sys.exit(1)

    step("🔄", "Convirtiendo a WAV con FFmpeg (16kHz mono)...", "running")
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-ar", "16000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        wav_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        step("FFmpeg", result.stderr[-300:], "error")
        sys.exit(1)
    size_mb = os.path.getsize(wav_path) / (1024*1024)
    step("🔊", f"WAV listo  ({size_mb:.1f} MB)", "done")

# ─────────────────────────────────────────────
# TRANSCRIPCIÓN CON WHISPER.CPP (Vulkan AMD)
# ─────────────────────────────────────────────
def transcribe_video(video_path):
    section("PASO 1 · Preparar audio")
    step("🎬", f"Video:  {Path(video_path).name}", "info")

    # Verificar whisper-cli y modelo antes de convertir (falla rápido)
    if not os.path.exists(CONFIG["whisper_cli"]):
        step("whisper-cli.exe", f"No encontrado en: {CONFIG['whisper_cli']}", "error")
        sys.exit(1)
    if not os.path.exists(CONFIG["whisper_model"]):
        step("Modelo Whisper", f"No encontrado en: {CONFIG['whisper_model']}", "error")
        sys.exit(1)

    # Todo el trabajo temporal va a una carpeta propia: nunca se toca ningún archivo del usuario
    with tempfile.TemporaryDirectory(prefix="video_assistant_") as tmp:
        wav_path = os.path.join(tmp, "audio.wav")
        output_base = os.path.join(tmp, "audio")
        convert_to_wav(video_path, wav_path)

        section("PASO 2 · Transcripción Whisper.cpp  [Vulkan]")
        step("⚡", f"GPU: dispositivo {CONFIG['whisper_gpu_device']}  |  Modelo: {Path(CONFIG['whisper_model']).name}", "info")
        step("🎙️ ", "Procesando audio...", "running")
        print()

        cmd = [
            CONFIG["whisper_cli"],
            "-m", CONFIG["whisper_model"],
            "-f", wav_path,
            "-l", CONFIG["whisper_language"],
            "--output-txt",
            "--output-file", output_base,
            "-t", str(CONFIG["whisper_threads"]),
            "--device", str(CONFIG["whisper_gpu_device"]),
            "--print-progress"
        ]

        t_start = time.time()
        result = subprocess.run(cmd, capture_output=False, text=True, shell=False,
                                cwd=str(Path(CONFIG["whisper_cli"]).parent))
        elapsed = time.time() - t_start

        if result.returncode != 0:
            step("Whisper", f"whisper-cli terminó con código {result.returncode} "
                            "(revisa la salida de arriba: GPU, modelo, parámetros)", "error")
            sys.exit(1)

        txt_path = output_base + ".txt"
        if not os.path.exists(txt_path):
            step("Transcripción", "No se generó el archivo .txt", "error")
            sys.exit(1)

        with open(txt_path, "r", encoding="utf-8") as f:
            transcript = f.read().strip()

    if not transcript:
        step("Transcripción", "El resultado está vacío (¿el video tiene audio?)", "error")
        sys.exit(1)

    saved_path = save_transcript(transcript, video_path)

    print_separator()
    step("📄", f"Transcripción guardada · {len(transcript):,} caracteres", "done")
    step("⏱️ ", f"Tiempo de transcripción: {elapsed:.1f}s", "info")

    return transcript, saved_path

# ─────────────────────────────────────────────
# VERIFICAR CONEXIÓN CON LM STUDIO
# ─────────────────────────────────────────────
def check_lmstudio():
    try:
        models = client.models.list()
        model_id = models.data[0].id if models.data else "desconocido"
        step("🧠", f"LM Studio conectado  ·  {model_id}", "done")
        return True
    except Exception as e:
        step("LM Studio", f"Sin conexión: {e}", "error")
        print("   → Asegúrate de que el servidor local está activo en LM Studio")
        return False

# ─────────────────────────────────────────────
# GENERAR RESUMEN
# ─────────────────────────────────────────────
SUMMARY_SYSTEM = ("Eres un asistente experto en analizar y resumir contenido educativo. "
                  "Responde siempre en español de forma clara y estructurada.")

def generate_summary(transcript, video_path):
    section("PASO 3 · Generando resumen")

    limit = CONFIG["context_limit"]
    if len(transcript) <= limit:
        context = transcript
    else:
        # Video largo: se resume por bloques y luego se unen los resúmenes (map-reduce)
        chunks = chunk_text(transcript, limit)
        step("📚", f"Video largo: {len(chunks)} bloques de ~{limit:,} caracteres", "info")
        partials = []
        for i, chunk in enumerate(chunks, 1):
            print(f"\n  ⏳ Bloque {i}/{len(chunks)}...", flush=True)
            partials.append(stream_chat([
                {"role": "system", "content": SUMMARY_SYSTEM},
                {"role": "user", "content": "Resume en detalle (puntos, conceptos y datos clave) esta parte "
                                            f"{i} de {len(chunks)} de una transcripción:\n\n{chunk}"},
            ]))
        print()
        context = "\n\n".join(f"[Parte {i}]\n{p}" for i, p in enumerate(partials, 1))

    prompt = f"""Analiza esta transcripción de un video educativo/tutorial y genera:

1. **Resumen general** (3-5 oraciones)
2. **Temas principales** tratados (lista con bullets)
3. **Conceptos clave** mencionados
4. **Puntos más importantes** a recordar
5. **Conclusión** o aprendizaje principal

Transcripción:
{context}"""

    summary = stream_chat([
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content": prompt},
    ])
    print("\n")

    summary_path = save_summary(summary, video_path)
    print(f"✅ Resumen guardado en: {summary_path}")

    return summary

# ─────────────────────────────────────────────
# CHAT INTERACTIVO
# ─────────────────────────────────────────────
def relevant_context(transcript, question, budget):
    """Si la transcripción no cabe, elige los bloques con más palabras en común con la pregunta"""
    if len(transcript) <= budget:
        return transcript
    size = max(budget // 4, 1000)
    chunks = chunk_text(transcript, size)
    words = {w for w in re.findall(r"\w{4,}", question.lower())}
    scored = []
    for idx, c in enumerate(chunks):
        low = c.lower()
        scored.append((sum(low.count(w) for w in words), idx))
    picked, used = [], 0
    for score, idx in sorted(scored, key=lambda t: (-t[0], t[1])):
        if used + len(chunks[idx]) > budget:
            continue
        picked.append(idx)
        used += len(chunks[idx])
    return "\n[...]\n".join(chunks[i] for i in sorted(picked))

def build_system_prompt(summary, context):
    return f"""Eres un asistente inteligente que responde preguntas sobre un video educativo/tutorial.

RESUMEN DEL VIDEO:
{summary[:2000]}

TRANSCRIPCIÓN COMPLETA:
{context}

Instrucciones:
- Responde SIEMPRE en español
- Basa tus respuestas en el contenido del video
- Si algo no está en el video, indícalo claramente
- Puedes hacer quizzes, explicar conceptos, hacer comparaciones, etc.
- Si el usuario escribe /think antes de su pregunta, razona paso a paso antes de responder"""

def chat_with_video(transcript, summary):
    long_video = len(transcript) > CONFIG["context_limit"]
    messages = [{"role": "system", "content": build_system_prompt(summary, transcript[:CONFIG["context_limit"]])}]

    print_separator("═")
    print("  💬  MODO CHAT ACTIVADO")
    print_separator("═")
    print("Comandos disponibles:")
    print("  /resumen     → muestra el resumen de nuevo")
    print("  /quiz        → genera un quiz sobre el video")
    print("  /conceptos   → lista todos los conceptos clave")
    print("  /think <preg>→ respuesta con razonamiento profundo")
    print("  salir        → terminar")
    print_separator()

    while True:
        try:
            user_input = input("\n🧑 Tú: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋 ¡Hasta luego!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["salir", "exit", "quit", "q"]:
            print("\n👋 ¡Hasta luego!")
            break

        # Comandos especiales
        if user_input == "/resumen":
            print(f"\n📋 {summary}")
            continue

        if user_input == "/quiz":
            user_input = "Genera un quiz de 5 preguntas con respuestas sobre los temas del video. Incluye las respuestas al final."

        if user_input == "/conceptos":
            user_input = "Lista todos los conceptos, términos técnicos y herramientas mencionadas en el video con una breve explicación de cada uno."

        if long_video:
            # Reemplaza el contexto por los fragmentos más relevantes a esta pregunta
            messages[0] = {"role": "system", "content": build_system_prompt(
                summary, relevant_context(transcript, user_input, CONFIG["context_limit"]))}

        messages.append({"role": "user", "content": user_input})

        print("\n🤖 Asistente: ", end="", flush=True)

        try:
            answer = stream_chat(messages)

            print()
            messages.append({"role": "assistant", "content": answer})

            # Evita que el historial crezca demasiado (mantiene últimos 10 turnos)
            if len(messages) > 22:
                messages = [messages[0]] + messages[-20:]

        except Exception as e:
            messages.pop()  # no dejar la pregunta sin respuesta en el historial
            print(f"\n❌ Error al conectar con LM Studio: {e}")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print_header()

    # Verificar LM Studio
    if not check_lmstudio():
        sys.exit(1)

    print_separator()

    # Obtener ruta del video
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        # Intentar cargar transcripción existente
        existing = load_existing_transcript()
        if existing:
            transcript, transcript_path = existing
            print(f"\n✅ Transcripción cargada: {transcript_path}")
            summary = generate_summary(transcript, transcript_path)
            chat_with_video(transcript, summary)
            return

        print()
        video_path = input("📹 Ruta del video: ").strip().strip('"')

    if not os.path.exists(video_path):
        print(f"❌ Archivo no encontrado: {video_path}")
        sys.exit(1)

    # Transcribir
    transcript, transcript_path = transcribe_video(video_path)

    # Generar resumen
    summary = generate_summary(transcript, video_path)

    # Chat interactivo
    chat_with_video(transcript, summary)


if __name__ == "__main__":
    main()