# 🎬 Video Assistant Local

> Transcribe, resume y chatea con tus videos locales — 100% offline, sin costos de API.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![LM Studio](https://img.shields.io/badge/LM%20Studio-Local%20LLM-purple)
![Whisper.cpp](https://img.shields.io/badge/Whisper.cpp-Vulkan-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Descripción

**Video Assistant Local** es una herramienta de línea de comandos que permite:

- 🎙️ **Transcribir** videos locales (clases, tutoriales, conferencias) sin subtítulos
- 📝 **Generar resúmenes estructurados** con conceptos clave y puntos importantes
- 💬 **Chatear interactivamente** sobre el contenido del video
- 🔒 **Procesamiento 100% local** — sin internet, sin APIs de pago

Inspirado en [CMTube-AI](https://github.com/rgcodeai/CMTube-AI), adaptado para videos locales.

---

## 🖥️ Requisitos de Hardware

| Componente | Mínimo | Recomendado |
|-----------|--------|-------------|
| RAM | 16 GB | 32 GB |
| VRAM | 8 GB | 16 GB |
| GPU | NVIDIA / AMD Vulkan | AMD RX 9060 XT o superior |
| Almacenamiento | 20 GB libres | 40 GB libres |

> ✅ Probado con AMD Radeon RX 9060 XT 16GB + 32GB RAM en Windows 11

---

## 🧰 Stack Tecnológico

| Componente | Herramienta | Función |
|-----------|-------------|---------|
| Transcripción | [Whisper.cpp](https://github.com/ggml-org/whisper.cpp) + Vulkan | Audio → Texto (GPU AMD) |
| LLM | [Qwen3-14B-Q4_K_M](https://huggingface.co/Qwen/Qwen3-14B-GGUF) vía LM Studio | Resumen y chat |
| Conversión audio | [FFmpeg](https://ffmpeg.org/) | Video → WAV |
| Interfaz | Python CLI | Interacción por consola |

---

## 📦 Instalación

### 1. Prerrequisitos

- [Python 3.11](https://www.python.org/downloads/)
- [Git](https://git-scm.com/)
- [FFmpeg](https://ffmpeg.org/download.html) (agregar al PATH)
- [LM Studio](https://lmstudio.ai/)

### 2. Clonar el repositorio

```bash
git clone https://github.com/Reapaerraziel/video-assistant-local.git
cd video-assistant-local
```

### 3. Crear entorno virtual e instalar dependencias

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 4. Descargar Whisper.cpp con soporte Vulkan

1. Ve a [Releases de Whisper.cpp](https://github.com/ggml-org/whisper.cpp/releases/latest)
2. Descarga `whisper-bin-x64-Release-vulkan.zip`
3. Extrae en `C:\AI\whisper-bin-x64\`
4. Crea la carpeta `models\` dentro y descarga el modelo:

```bash
# Modelo recomendado (large-v3 ~3GB)
# Descarga desde: https://huggingface.co/ggerganov/whisper.cpp
# Coloca en: C:\AI\whisper-bin-x64\Release\models\ggml-large-v3.bin
```

### 5. Configurar LM Studio

1. Descarga [LM Studio](https://lmstudio.ai/)
2. Busca y descarga `Qwen3-14B-Q4_K_M-GGUF`
3. Carga el modelo con **Context Length: 32768**
4. Activa el servidor local: `Local Server` → `Start Server`

---

## ⚙️ Configuración

Copia `config.example.json` como `config.json` (junto a `video_assistant.py`) y ajusta solo lo que cambie; `config.json` no se sube a git. También puedes usar variables de entorno `VIDEO_ASSISTANT_<CLAVE>`, por ejemplo `VIDEO_ASSISTANT_WHISPER_CLI`.

```json
{
    "lmstudio_url": "http://localhost:1234/v1",
    "lmstudio_model": "local-model",
    "whisper_cli": "C:\\AI\\whisper-bin-x64\\Release\\whisper-cli.exe",
    "whisper_model": "C:\\AI\\whisper-bin-x64\\Release\\models\\ggml-large-v3.bin",
    "whisper_language": "es",
    "whisper_gpu_device": 0,
    "context_limit": 80000,
    "output_dir": "transcripciones"
}
```

Si la transcripción supera `context_limit`, el resumen se genera por bloques y el chat usa los fragmentos más relevantes a cada pregunta.

---

## 🚀 Uso

```bash
# Activar entorno virtual
venv\Scripts\activate

# Ejecutar con un video
python video_assistant.py "C:\ruta\a\tu\video.mp4"
```

### Flujo de ejecución

```
PASO 1 · Convirtiendo video a WAV (FFmpeg)
PASO 2 · Transcribiendo con Whisper.cpp + Vulkan
PASO 3 · Generando resumen con Qwen3
PASO 4 · Chat interactivo
```

### Comandos del chat

| Comando | Acción |
|---------|--------|
| `/resumen` | Muestra el resumen completo |
| `/quiz` | Genera preguntas de repaso |
| `/conceptos` | Lista los conceptos clave |
| `/think` | Activa modo razonamiento profundo |
| `salir` | Termina la sesión |

---

## 📁 Estructura del Proyecto

```
video-assistant-local/
├── video_assistant.py      # Script principal
├── requirements.txt        # Dependencias Python
├── README.md
├── whisper/
│   ├── whisper-cli.exe
│   ├── whisper.dll
│   ├── ggml.dll
│   └── models/
│       └── ggml-large-v3.bin
└── transcripts/            # Transcripciones generadas (auto)
```

---

## 🔧 Solución de Problemas

### Error: contexto insuficiente
```
n_keep >= n_ctx
```
**Solución:** En LM Studio, aumenta el Context Length a 32768 y recarga el modelo.

### Whisper usa CPU en lugar de GPU
Verifica que descargaste la versión **Vulkan** de Whisper.cpp. En la salida debe aparecer:
```
ggml_vulkan: Found 1 Vulkan devices: AMD Radeon RX 9060 XT
```

### FFmpeg no encontrado
Asegúrate de que FFmpeg esté en el PATH del sistema:
```bash
ffmpeg -version
```

---

## 📊 Rendimiento Estimado

| Modelo Whisper | Video 1h | GPU AMD (Vulkan) |
|---------------|----------|-----------------|
| `medium` | ~8 min | ✅ |
| `large-v3` | ~15 min | ✅ |

| Contexto LLM | Duración video soportada |
|-------------|--------------------------|
| 4,096 tokens | ~10 min |
| 32,768 tokens | ~60-90 min |

---

## 🗺️ Roadmap

- [ ] Interfaz web local (Streamlit)
- [ ] Soporte para múltiples videos / carpetas
- [ ] Exportar resumen a PDF/Markdown
- [ ] Timestamps en la transcripción
- [ ] Soporte multiidioma automático

---

## 🙏 Créditos

- [CMTube-AI](https://github.com/rgcodeai/CMTube-AI) — Inspiración del proyecto
- [Whisper.cpp](https://github.com/ggml-org/whisper.cpp) — Transcripción eficiente
- [LM Studio](https://lmstudio.ai/) — Servidor LLM local
- [Qwen3](https://huggingface.co/Qwen) — Modelo de lenguaje

---

## 📄 Licencia

MIT License — libre para usar, modificar y distribuir.