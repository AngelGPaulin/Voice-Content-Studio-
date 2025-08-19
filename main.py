import os
import torch
import soundfile as sf
import whisper
import re
import ChatTTS
import numpy as np
import moviepy.editor as mp
import nltk
from nltk.tokenize import sent_tokenize
import time

# Ensure NLTK punkt tokenizer is downloaded
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    nltk.download('punkt')

# --- GLOBAL CONFIGURATION ---
# Folder paths
project_root = os.path.dirname(os.path.abspath(__file__))

AUDIO_DIR = os.path.join(project_root, "audio")
SUBTITLES_DIR = os.path.join(project_root, "subtitles")
VIDEOS_DIR = os.path.join(project_root, "videos")
FINAL_VIDEO_DIR = os.path.join(project_root, "final_video")
TEXT_DIR = os.path.join(project_root, "texts")
VOICES_DIR = os.path.join(project_root, "voices")

# File names
input_text_filename = "input_text.txt"
input_video_filename = "Minecraft.mp4"
output_audio_filename = "Reddit_audio.wav"
output_srt_filename = "Reddit_subtitles.srt"
output_video_filename = "Reddit.mp4"
speaker_voice_filename = "speaker_women.pt"

# Full path construction
input_text_path = os.path.join(TEXT_DIR, input_text_filename)
input_video_path = os.path.join(VIDEOS_DIR, input_video_filename)
output_audio_path = os.path.join(AUDIO_DIR, output_audio_filename)
output_srt_path = os.path.join(SUBTITLES_DIR, output_srt_filename)
output_video_path = os.path.join(FINAL_VIDEO_DIR, output_video_filename)
speaker_voice_path = os.path.join(VOICES_DIR, speaker_voice_filename)

# Video dimensions for TikTok (vertical)
final_video_size = (1080, 1920)

# Device configuration (CPU/GPU)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando el dispositivo: {device}")

# --- MODEL INITIALIZATION ---
try:
    print("\nInicializando ChatTTS...")
    chat = ChatTTS.Chat()
    chat.load(compile=False, device=device)
    print("¡Modelos de ChatTTS cargados correctamente!")
except Exception as e:
    print(f"Error al cargar ChatTTS: {e}")
    exit()

# --- HELPER FUNCTIONS ---
def parse_time(time_str):
    """Convierte un string de tiempo (HH:MM:SS,mmm) a segundos."""
    parts = re.split('[:,]', time_str)
    hours = int(parts[0])
    minutes = int(parts[1])
    seconds = int(parts[2])
    milliseconds = int(parts[3])
    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000.0

def format_timestamp(seconds, always_include_hours=False, decimal_marker=','):
    """Formatea segundos en una cadena de tiempo SRT."""
    if seconds is None: return "00:00:00,000"

    milliseconds = int(round(seconds * 1000.0))
    hours = milliseconds // 3_600_000
    milliseconds %= 3_600_000
    minutes = milliseconds // 60_000
    milliseconds %= 60_000
    seconds = milliseconds // 1_000
    milliseconds %= 1_000

    if always_include_hours or hours > 0:
        timestamp = f"{hours:02d}:{minutes:02d}:{seconds:02d}{decimal_marker}{milliseconds:03d}"
    else:
        timestamp = f"{minutes:02d}:{seconds:02d}{decimal_marker}{milliseconds:03d}"
    return timestamp

def srt_to_subtitles_clips(segments, video_size):
    """
    Procesa segmentos de transcripción (con timestamps de palabras) y crea una lista de TextClip para cada subtítulo,
    aplicando estilo personalizado y limitando a un máximo de 3 palabras por subtítulo,
    mostrando todo el texto en segmentos.
    """
    subtitles = []

    for segment in segments:
        # Usar los timestamps a nivel de palabra si están disponibles
        if 'words' in segment and segment['words']:
            words_data = segment['words']
            num_words = len(words_data)

            current_word_index = 0
            while current_word_index < num_words:
                # Obtiene las palabras para el fragmento de subtítulo actual (máximo 1-3)
                # Mantener en 1 palabra por ahora para mayor granularidad.
                chunk_words_data = words_data[current_word_index : current_word_index + 1]
                
                # Obtiene el texto a mostrar, eliminando espacios extra
                display_text = " ".join([word_info['word'].strip() for word_info in chunk_words_data])

                # Obtiene el tiempo de inicio y fin preciso para este fragmento
                chunk_start_time = chunk_words_data[0]['start']
                chunk_end_time = chunk_words_data[-1]['end']

                # Crea el TextClip para este fragmento
                try:
                    txt_clip = mp.TextClip(
                        display_text,
                        fontsize=120,           # Tamaño de fuente aumentado para mejor visibilidad
                        color='white',          # Color de relleno blanco
                        font='Impact',          # Intentando la fuente 'Impact' para un aspecto audaz
                        stroke_color='black',   # Color de trazo negro
                        stroke_width=6,         # Ancho de trazo aumentado para un contorno más prominente
                        size=(video_size[0] * 0.9, None), # Cuadro de texto más ancho para acomodar una fuente más grande
                        method='caption'        # Todavía útil para el ajuste interno si una palabra es demasiado larga
                    )
                except Exception as e:
                    print(f"Error al cargar la fuente 'Impact': {e}. Intentando 'Arial-Bold'.")
                    try:
                        txt_clip = mp.TextClip(
                            display_text,
                            fontsize=120,
                            color='white',
                            font='Arial-Bold', # Fallback a Arial-Bold. Aquí puedes probar "Arial-Italic" si la tienes instalada
                            stroke_color='black',
                            stroke_width=6,
                            size=(video_size[0] * 0.9, None),
                            method='caption'
                        )
                    except Exception as e_fallback:
                        print(f"Error al cargar la fuente 'Arial-Bold': {e_fallback}. Volviendo a la fuente por defecto.")
                        txt_clip = mp.TextClip(
                            display_text,
                            fontsize=120,
                            color='white',
                            stroke_color='black',
                            stroke_width=6,
                            size=(video_size[0] * 0.9, None),
                            method='caption'
                        )

                txt_clip = txt_clip.set_start(chunk_start_time).set_duration(chunk_end_time - chunk_start_time)
                txt_clip = txt_clip.set_position('center') # Mantener el texto centrado
                subtitles.append(txt_clip)

                current_word_index += 1 # Avanza al siguiente fragmento
        else:
            # Fallback si por alguna razón no hay timestamps de palabras (menos preciso)
            print(f"Advertencia: No se encontraron timestamps de palabras para el segmento: {segment.get('text', 'N/A')}. Usando tiempos de segmento.")
            display_text = segment['text'].strip()
            start_time = segment['start']
            end_time = segment['end']

            words = display_text.split()
            num_words = len(words)
            segment_duration = end_time - start_time
            
            if num_words > 0:
                duration_per_word = segment_duration / num_words
            else:
                duration_per_word = 0

            current_word_index_fallback = 0
            while current_word_index_fallback < num_words:
                chunk_words = words[current_word_index_fallback : current_word_index_fallback + 1] # Mantener en 1 palabra por ahora
                display_text_fallback = " ".join(chunk_words)

                chunk_start_time_fallback = start_time + (current_word_index_fallback * duration_per_word)
                chunk_end_time_fallback = chunk_start_time_fallback + (len(chunk_words) * duration_per_word)
                
                if chunk_end_time_fallback > end_time:
                    chunk_end_time_fallback = end_time

                try:
                    txt_clip = mp.TextClip(
                        display_text_fallback,
                        fontsize=120,
                        color='white',
                        font='Impact',
                        stroke_color='black',
                        stroke_width=6,
                        size=(video_size[0] * 0.9, None),
                        method='caption'
                    )
                except Exception as e:
                    print(f"Error al cargar la fuente 'Impact': {e}. Intentando 'Arial-Bold'.")
                    try:
                        txt_clip = mp.TextClip(
                            display_text_fallback,
                            fontsize=120,
                            color='white',
                            font='Arial-Bold',
                            stroke_color='black',
                            stroke_width=6,
                            size=(video_size[0] * 0.9, None),
                            method='caption'
                        )
                    except Exception as e_fallback:
                        print(f"Error al cargar la fuente 'Arial-Bold': {e_fallback}. Volviendo a la fuente por defecto.")
                        txt_clip = mp.TextClip(
                            display_text_fallback,
                            fontsize=120,
                            color='white',
                            stroke_color='black',
                            stroke_width=6,
                            size=(video_size[0] * 0.9, None),
                            method='caption'
                        )

                txt_clip = txt_clip.set_start(chunk_start_time_fallback).set_duration(chunk_end_time_fallback - chunk_start_time_fallback)
                txt_clip = txt_clip.set_position('center')
                subtitles.append(txt_clip)
                current_word_index_fallback += 1

    return subtitles

# --- PRINCIPAL FUNCTIONS ---
def generate_chattts_audio():
    """Lee el texto de un archivo, lo divide en oraciones y luego en fragmentos más pequeños,
    los convierte a voz, y finalmente concatena el audio."""
    try:
        with open(input_text_path, 'r', encoding='utf-8') as f:
            full_text = f.read()
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo '{input_text_path}'. Creando uno de ejemplo.")
        os.makedirs(TEXT_DIR, exist_ok=True)
        with open(input_text_path, 'w', encoding='utf-8') as f:
            f.write("Hola, este es un texto de prueba para la conversión de voz.")
        full_text = "Hola, este es un texto de prueba para la conversión de voz."

    print(f"\nGenerando audio para el texto con {speaker_voice_path}:")
    print(full_text)

    try:
        spk = torch.load(speaker_voice_path, map_location=device)
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo del hablante en '{speaker_voice_path}'.")
        return None, None # Modificado para devolver None para full_text también

    params_infer_code = ChatTTS.Chat.InferCodeParams(
        spk_emb=spk,
        temperature=0.3,
        top_P=0.7,
        top_K=20,
    )
    # MODIFICACIÓN CLAVE 1: Eliminar el prompt de ChatTTS para reducir alucinaciones
    params_refine_text = ChatTTS.Chat.RefineTextParams(
        prompt='', # Se ha eliminado el prompt '[oral_2][laugh_0][break_6]'
    )

    all_audio_data = []
    
    # Split the text into sentences
    sentences = sent_tokenize(full_text)
    
    # MODIFICACIÓN CLAVE: Aumentar el tamaño máximo del fragmento para TTS
    # Esto permite a ChatTTS generar segmentos de voz más largos y naturales,
    # reduciendo la necesidad de concatenar tantos "pedazos".
    MAX_CHARS_PER_TTS_CHUNK = 200 # Aumentado de 100 a 200

    # Nueva lógica para fragmentar el texto de manera más inteligente
    # para mejorar la fluidez de la voz generada.
    text_chunks_for_tts = []
    current_chunk = ""
    for sentence in sentences:
        # Si añadir la siguiente oración hace que el chunk actual sea demasiado largo,
        # o si la oración actual por sí misma es muy larga, procesa el chunk actual
        # y comienza uno nuevo.
        if len(current_chunk) + len(sentence) + (1 if current_chunk else 0) > MAX_CHARS_PER_TTS_CHUNK:
            if current_chunk: # Añade el chunk actual si no está vacío
                text_chunks_for_tts.append(current_chunk.strip())
            current_chunk = sentence.strip() # Comienza un nuevo chunk con la oración actual
        else:
            current_chunk += (" " if current_chunk else "") + sentence.strip()

    if current_chunk: # Añade cualquier chunk restante
        text_chunks_for_tts.append(current_chunk.strip())

    # --- LIMPIEZA DE CARACTERES Y NORMALIZACIÓN DE TEXTO ---
    # Se aplica la limpieza a los chunks ya formados.
    cleaned_and_normalized_chunks = []
    for chunk in text_chunks_for_tts:
        temp_chunk = chunk.replace("'", "").replace('"', '').replace(':', ', ').replace('-', ' ').replace('—', ' ')
        cleaned_chunk = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', temp_chunk)
        cleaned_chunk = re.sub(r'\s+', ' ', cleaned_chunk).strip()
        if cleaned_chunk:
            cleaned_and_normalized_chunks.append(cleaned_chunk)
    
    final_chunks_to_process = cleaned_and_normalized_chunks

    # Process each smaller chunk individually and concatenate audio
    print(f"Total de fragmentos de texto (limpios y normalizados) para procesar: {len(final_chunks_to_process)}")
    for i, chunk in enumerate(final_chunks_to_process):
        print(f"Procesando fragmento {i+1}/{len(final_chunks_to_process)} (longitud: {len(chunk)}): {chunk[:70]}...")
        
        chunk_for_tts = chunk.strip()

        try:
            wavs_chunk = chat.infer(
                [chunk_for_tts],
                params_refine_text=params_refine_text,
                params_infer_code=params_infer_code,
            )
            if isinstance(wavs_chunk[0], torch.Tensor):
                audio_data_chunk = wavs_chunk[0].cpu().numpy()
            elif isinstance(wavs_chunk[0], np.ndarray):
                audio_data_chunk = wavs_chunk[0]
            else:
                raise TypeError(f"El tipo de dato de audio retornado no es soportado: {type(wavs_chunk[0])}")
            
            all_audio_data.append(audio_data_chunk)
            
            # Siempre añade una pequeña pausa universal entre chunks para transiciones más suaves
            if i < len(final_chunks_to_process) - 1:
                universal_silence_duration_samples = int(0.05 * 24000) # 0.05 segundos de silencio universal
                universal_silent_chunk = np.zeros(universal_silence_duration_samples, dtype=audio_data_chunk.dtype)
                all_audio_data.append(universal_silent_chunk)

            # Añade una pausa más larga solo si el chunk original terminó con puntuación de fin de oración
            # y no es el último chunk. Esta pausa se añade *adicionalmente* a la universal.
            if chunk.strip().endswith(('.', '!', '?', ';')) and i < len(final_chunks_to_process) - 1:
                sentence_end_silence_duration_samples = int(0.15 * 24000) # 0.15 segundos adicionales para un total de 0.2s
                sentence_end_silent_chunk = np.zeros(sentence_end_silence_duration_samples, dtype=audio_data_chunk.dtype)
                all_audio_data.append(sentence_end_silent_chunk)

        except Exception as e:
            print(f"Error al generar audio para el fragmento '{chunk[:100]}...': {e}. Saltando este fragmento.")
            continue

    if not all_audio_data:
        print("No se pudo generar audio para ninguna parte del texto.")
        return None, None

    # Concatenate all generated audio chunks
    final_audio_data = np.concatenate(all_audio_data)

    os.makedirs(AUDIO_DIR, exist_ok=True)
    sf.write(output_audio_path, final_audio_data, 24000) # Assuming 24000 Hz sample rate
    print(f"Audio guardado en: {output_audio_path}")
    return output_audio_path, full_text

def transcribe_audio_to_srt(audio_file_path, original_text): # Añadido original_text como parámetro
    """Transcribe un archivo de audio y guarda el resultado como subtítulos SRT."""
    print(f"\nIniciando transcripción de audio: {audio_file_path}")

    try:
        # MODIFICACIÓN CLAVE: Cambiar a un modelo Whisper más pequeño (medium) para evitar CUDA out of memory
        # El modelo "medium" es un buen equilibrio entre precisión y requisitos de memoria.
        model = whisper.load_model("medium", device=device) # Cambiado de "large-v2" a "medium"
        
        # MODIFICACIÓN CLAVE: Especificar el idioma de la transcripción (inglés)
        # Y añadir el texto original como initial_prompt para guiar la transcripción.
        result = model.transcribe(
            audio_file_path,
            fp16=False,
            word_timestamps=True,
            language="en",
            initial_prompt=original_text # Se ha añadido el texto original como prompt inicial
        )

        os.makedirs(SUBTITLES_DIR, exist_ok=True)
        with open(output_srt_path, "w", encoding="utf-8") as srt_file:
            for i, segment in enumerate(result["segments"]):
                start_time = format_timestamp(segment['start'], always_include_hours=True, decimal_marker=',')
                end_time = format_timestamp(segment['end'], always_include_hours=True, decimal_marker=',')
                srt_file.write(f"{i + 1}\n")
                srt_file.write(f"{start_time} --> {end_time}\n")
                srt_file.write(f"{segment['text'].strip()}\n\n")

        print(f"Transcripción y subtítulos guardados en: {output_srt_path}")
        return result

    except Exception as e:
        print(f"Error durante la transcripción: {e}")
        return None

def create_final_video(srt_data):
    """
    Combina el video, el audio generado y los subtítulos en un video final.
    Ahora el video se recorta, redimensiona y ajusta su duración.
    """
    try:
        print(f"\nCargando video: {input_video_path}")
        video_clip = mp.VideoFileClip(input_video_path)

        w, h = video_clip.size
        target_w, target_h = final_video_size

        if w > h:
            crop_width = h * target_w / target_h
            x1 = (w - crop_width) / 2
            x2 = x1 + crop_width
            video_clip = video_clip.crop(x1=x1, width=crop_width)

        final_clip = video_clip.resize(newsize=final_video_size)

        print(f"Cargando audio: {output_audio_path}")
        audio_clip = mp.AudioFileClip(output_audio_path)

        final_clip = final_clip.set_duration(audio_clip.duration)

        final_clip = final_clip.set_audio(audio_clip)

        print("Generando subtítulos desde los datos de transcripción...")
        subtitles_clips = srt_to_subtitles_clips(srt_data["segments"], final_clip.size)

        final_video = mp.CompositeVideoClip([final_clip] + subtitles_clips)

        os.makedirs(FINAL_VIDEO_DIR, exist_ok=True)
        print(f"Escribiendo el archivo de salida: {output_video_path}")
        final_video.write_videofile(
            output_video_path,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile='temp-audio.m4a',
            remove_temp=True,
            fps=final_video.fps
        )

        final_video.close()
        video_clip.close()
        audio_clip.close()
        print("\n¡Proceso de creación de video finalizado con éxito!")
    except FileNotFoundError as e:
        print(f"Error: No se pudo encontrar el archivo necesario: {e}")
    except Exception as e:
        print(f"Ocurrió un error inesperado al crear el video: {e}")
        print("Sugerencia: Si el error es 'WinError 32', el archivo 'temp-audio.m4a' podría estar bloqueado.")
        print("Asegúrate de que ningún otro programa (reproductor de video, explorador de archivos) esté usando los archivos generados o intenta reiniciar el script después de unos segundos.")
        print("También puedes probar a eliminar manualmente 'temp-audio.m4a' antes de volver a ejecutar si el error persiste.")

if __name__ == "__main__":
    audio_file, original_text_content = generate_chattts_audio() # Captura el texto original
    if audio_file and original_text_content:
        srt_result = transcribe_audio_to_srt(audio_file, original_text_content) # Pasa el texto original
        if srt_result:
            create_final_video(srt_result)
