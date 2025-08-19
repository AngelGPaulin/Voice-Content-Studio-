import os
import torch
import soundfile as sf
import whisper
import re
import numpy as np
import moviepy.editor as mp
import json # Importar la librería JSON
from transformers import pipeline # Asegúrate de importar pipeline

# --- CONFIGURACIÓN GLOBAL ---
# Rutas de carpetas
project_root = os.path.dirname(os.path.abspath(__file__))

# Las carpetas se crearán si no existen
AUDIO_TEMP_DIR = os.path.join(project_root, "audio_temp_Music") # Carpeta temporal para el audio extraído
SUBTITLES_DIR = os.path.join(project_root, "subtitles")
VIDEOS_DIR = os.path.join(project_root, "videos") # Carpeta donde debe estar tu video de entrada
FINAL_VIDEO_DIR = os.path.join(project_root, "final_video")

# Nombres de archivos
input_video_filename = "MusicVideo.mp4" # Asegúrate de que este video esté en la carpeta 'videos'
extracted_audio_filename = "MusicVideo_audio.wav" # Nombre para el archivo de audio extraído temporalmente
output_srt_filename = "MusicVideo_subtitles.srt" # SRT para referencia, no usado directamente para el video final ahora
output_video_filename = "MusicVideo_with_subtitles.mp4" # Cambiado para evitar sobrescribir el original
editable_json_filename = "MusicVideo_editable_subtitles.json" # Nuevo archivo JSON editable

# Construcción de rutas completas
input_video_path = os.path.join(VIDEOS_DIR, input_video_filename)
extracted_audio_path = os.path.join(AUDIO_TEMP_DIR, extracted_audio_filename)
output_srt_path = os.path.join(SUBTITLES_DIR, output_srt_filename)
output_video_path = os.path.join(FINAL_VIDEO_DIR, output_video_filename)
editable_json_path = os.path.join(SUBTITLES_DIR, editable_json_filename) # Ruta completa para el JSON

# Dimensiones del video final (ej. para TikTok, formato vertical)
final_video_size = (1080, 1920)

# Configuración del dispositivo (CPU/GPU)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando el dispositivo: {device}")

# --- CONFIGURACIÓN DE HUGGING FACE TRANSLATOR ---
# Inicializar el pipeline de traducción una sola vez
# Se recomienda un modelo específico para inglés a español para mejor rendimiento
# Descargará el modelo la primera vez que se ejecute.
try:
    # Cambiado a 'en-es' para traducir de inglés a español
    huggingface_translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-es", device=0 if device == 'cuda' else -1)
    print("Modelo de Hugging Face Transformers cargado exitosamente (inglés a español).")
except Exception as e:
    print(f"Error al cargar el modelo de Hugging Face Transformers: {e}")
    print("Asegúrate de tener instalada la biblioteca 'transformers' y 'sentencepiece'.")
    print("Intentando cargar un modelo más pequeño o alternativo si el anterior falla.")
    try:
        # Fallback a un modelo más genérico o a la CPU si hay problemas con CUDA
        huggingface_translator = pipeline("translation_en_to_es", model="Helsinki-NLP/opus-mt-en-es", device=-1) # Forzar CPU
        print("Modelo de Hugging Face Transformers cargado en CPU como fallback (inglés a español).")
    except Exception as e_fallback:
        print(f"Error incluso con el modelo fallback de Hugging Face: {e_fallback}")
        huggingface_translator = None # Indicar que la traducción no estará disponible

# --- FUNCIONES DE AYUDA ---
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

def translate_text_with_huggingface(text_to_translate):
    """
    Traduce el texto dado usando Hugging Face Transformers.
    Asume traducción de inglés a español con el modelo pre-cargado.
    """
    if not text_to_translate.strip():
        return ""
    
    if huggingface_translator is None:
        print("Advertencia: El traductor de Hugging Face no está disponible. Retornando texto original.")
        return text_to_translate

    try:
        translated_result = huggingface_translator(text_to_translate)
        if translated_result and translated_result[0] and 'translation_text' in translated_result[0]:
            translated_text = translated_result[0]['translation_text'].strip()
            return translated_text
        else:
            print(f"Advertencia: No se encontró 'translation_text' en la respuesta de Hugging Face para: '{text_to_translate}'")
            return text_to_translate # Retorna el original si la traducción falla
    except Exception as e:
        print(f"Error al traducir con Hugging Face: {e}. Texto original: '{text_to_translate}'")
        return text_to_translate # Retorna el original en caso de error

def save_editable_subtitles_to_json(segments, json_path):
    """
    Guarda los segmentos de transcripción (original y traducidos) en un archivo JSON editable.
    Este archivo puede ser modificado manualmente por el usuario.
    """
    print(f"\nGuardando subtítulos en formato editable JSON en: {json_path}")
    editable_data = []
    for i, segment in enumerate(segments):
        original_text = segment['text'].strip()
        translated_text = translate_text_with_huggingface(original_text) # Traducir aquí para el JSON (segmento completo)

        editable_data.append({
            'id': i + 1,
            'start': segment['start'],
            'end': segment['end'],
            'original_text_en': original_text,
            'translated_text_es': translated_text,
            'words': segment.get('words', []) # Incluir datos de palabras para referencia, aunque no se usen para chunking aquí
        })
    
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(editable_data, f, ensure_ascii=False, indent=4)
        print("Archivo JSON de subtítulos editable guardado exitosamente.")
    except Exception as e:
        print(f"Error al guardar el archivo JSON de subtítulos: {e}")

def load_editable_subtitles_from_json(json_path):
    """
    Carga los segmentos de subtítulos desde un archivo JSON editable.
    """
    print(f"\nCargando subtítulos desde el archivo JSON editable: {json_path}")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print("Archivo JSON de subtítulos cargado exitosamente.")
        return data
    except FileNotFoundError:
        print(f"Error: El archivo JSON de subtítulos '{json_path}' no fue encontrado.")
        return None
    except json.JSONDecodeError as e:
        print(f"Error al decodificar el archivo JSON: {e}. Asegúrate de que el JSON esté bien formado.")
        return None
    except Exception as e:
        print(f"Error al cargar el archivo JSON de subtítulos: {e}")
        return None

def srt_to_subtitles_clips(segments_for_clips, video_size):
    """
    Procesa segmentos de subtítulos y crea TextClips.
    Tanto el texto en inglés como el español se mostrarán por segmento completo,
    sincronizados con los tiempos del segmento.
    """
    subtitles = []
    
    spanish_text_y_position = video_size[1] * 0.47 # Ligeramente arriba del centro
    english_text_y_position = video_size[1] * 0.6 # Ligeramente debajo del centro

    for segment_data in segments_for_clips:
        original_english_segment_text = segment_data.get('original_text_en', '').strip()
        full_translated_spanish_segment_text = segment_data.get('translated_text_es', '').strip()
        
        segment_start_time = segment_data['start']
        segment_end_time = segment_data['end']
        segment_duration = segment_end_time - segment_start_time

        # Convertir a MAYÚSCULAS para ambos idiomas
        display_text_en = original_english_segment_text.upper()
        display_text_es = full_translated_spanish_segment_text.upper()

        # --- Crear Clip de Texto Blanco (Español Traducido - Segmento Completo) ---
        if display_text_es:
            try:
                txt_clip_es = mp.TextClip(
                    display_text_es,
                    fontsize=70,
                    color='white',
                    font='Impact',
                    stroke_color='black',
                    stroke_width=6,
                    size=(video_size[0] * 0.9, None), # Ancho para el 90% del video, altura auto
                    method='caption'
                )
            except Exception as e:
                print(f"Error al cargar la fuente 'Impact' para español: {e}. Intentando 'Arial-Bold'.")
                txt_clip_es = mp.TextClip(
                    display_text_es,
                    fontsize=70, color='white', font='Arial-Bold', stroke_color='black', stroke_width=6,
                    size=(video_size[0] * 0.9, None), method='caption'
                )
            txt_clip_es = txt_clip_es.set_start(segment_start_time).set_duration(segment_duration)
            txt_clip_es = txt_clip_es.set_position(('center', spanish_text_y_position))
            subtitles.append(txt_clip_es)

        # --- Crear Clip de Texto Gris (Inglés Original - Segmento Completo) ---
        if display_text_en:
            try:
                txt_clip_en = mp.TextClip(
                    display_text_en,
                    fontsize=35,
                    color='#A9A9A9', # Color gris
                    font='Arial-BoldItalic', # <<-- Asegúrate de que esta fuente esté instalada
                    stroke_color='black',
                    stroke_width=1,
                    size=(video_size[0] * 0.8, None), # Ancho para el 80% del video, altura auto
                    method='caption'
                )
            except Exception as e:
                print(f"Error al cargar la fuente 'Arial-BoldItalic' para inglés: {e}. Volviendo a 'Arial'.")
                txt_clip_en = mp.TextClip(
                    display_text_en,
                    fontsize=35, color='#A9A9A9', font='Arial', stroke_color='black', stroke_width=1,
                    size=(video_size[0] * 0.8, None), method='caption'
                )
            txt_clip_en = txt_clip_en.set_start(segment_start_time).set_duration(segment_duration)
            txt_clip_en = txt_clip_en.set_position(('center', english_text_y_position))
            subtitles.append(txt_clip_en)

    return subtitles

# --- FUNCIONES PRINCIPALES (sin cambios) ---
def extract_audio_from_video(video_file_path, output_audio_file_path):
    print(f"\nExtrayendo audio de: {video_file_path}")
    try:
        video_clip = mp.VideoFileClip(video_file_path)
        audio_clip = video_clip.audio
        os.makedirs(os.path.dirname(output_audio_file_path), exist_ok=True)
        audio_clip.write_audiofile(output_audio_file_path, codec='pcm_s16le')
        video_clip.close()
        audio_clip.close()
        print(f"Audio extraído y guardado en: {output_audio_file_path}")
        return output_audio_file_path
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo de video '{video_file_path}'.")
        return None
    except Exception as e:
        print(f"Error al extraer el audio del video: {e}")
        return None

def transcribe_audio_to_srt(audio_file_path):
    print(f"\nIniciando transcripción de audio: {audio_file_path}")
    try:
        model = whisper.load_model("small", device=device)
        result = model.transcribe(audio_file_path, fp16=False, word_timestamps=True)
        os.makedirs(SUBTITLES_DIR, exist_ok=True)
        with open(output_srt_path, "w", encoding="utf-8") as srt_file:
            for i, segment in enumerate(result["segments"]):
                start_time = format_timestamp(segment['start'], always_include_hours=True, decimal_marker=',')
                end_time = format_timestamp(segment['end'], always_include_hours=True, decimal_marker=',')
                srt_file.write(f"{i + 1}\n")
                srt_file.write(f"{start_time} --> {end_time}\n")
                srt_file.write(f"{segment['text'].strip()}\n\n")
        print(f"Transcripción y subtítulos SRT guardados en: {output_srt_path}")
        return result
    except Exception as e:
        print(f"Error durante la transcripción: {e}")
        return None

def create_final_video(segments_to_use):
    try:
        print(f"\nCargando video: {input_video_path}")
        video_clip = mp.VideoFileClip(input_video_path)

        w, h = video_clip.size
        target_w, target_h = final_video_size

        video_ar = w / h
        target_ar = target_w / target_h

        if video_ar > target_ar:
            new_width = h * target_ar
            x_center = w / 2
            x1 = x_center - (new_width / 2)
            video_clip = video_clip.crop(x1=x1, width=new_width)
        elif video_ar < target_ar:
            new_height = w / target_ar
            y_center = h / 2
            y1 = y_center - (new_height / 2)
            video_clip = video_clip.crop(y1=y1, height=new_height)

        final_clip = video_clip.resize(newsize=final_video_size)
        final_clip = final_clip.set_opacity(0.3)

        fixed_text = "@lyric.flow_"
        try:
            fixed_text_clip = mp.TextClip(
                fixed_text,
                fontsize=40,
                color='#FFFF00',
                font='Arial',
                stroke_color='black',
                stroke_width=1,
                size=(final_clip.size[0] * 0.8, None),
                method='caption'
            )
        except Exception as e:
            print(f"Error al cargar la fuente 'Arial' para texto fijo: {e}. Intentando 'Arial-Bold'.")
            fixed_text_clip = mp.TextClip(
                fixed_text,
                fontsize=40, color='#FFFF00', font='Arial-Bold', stroke_color='black', stroke_width=1,
                size=(final_clip.size[0] * 0.8, None), method='caption'
            )
        fixed_text_clip = fixed_text_clip.set_duration(final_clip.duration)
        fixed_text_clip = fixed_text_clip.set_position(('center', 'bottom')).margin(bottom=300, opacity=0)

        print("Generando subtítulos desde los datos de transcripción/traducción (posiblemente editados)...")
        dynamic_subtitles_clips = srt_to_subtitles_clips(segments_to_use, final_clip.size)

        final_video = mp.CompositeVideoClip([final_clip, fixed_text_clip] + dynamic_subtitles_clips)

        os.makedirs(FINAL_VIDEO_DIR, exist_ok=True)
        print(f"Escribiendo el archivo de salida: {output_video_path}")
        final_video.write_videofile(
            output_video_path,
            codec='libx264',
            audio_codec='aac',
            temp_audiofile='temp-audio-Music.m4a',
            remove_temp=True,
            fps=final_video.fps
        )

        final_video.close()
        video_clip.close()
        print("\n¡Proceso de creación de video finalizado con éxito!")
    except FileNotFoundError as e:
        print(f"Error: No se pudo encontrar el archivo necesario: {e}")
    except Exception as e:
        print(f"Ocurrió un error inesperado al crear el video: {e}")

if __name__ == "__main__":
    os.makedirs(AUDIO_TEMP_DIR, exist_ok=True)
    os.makedirs(SUBTITLES_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)
    os.makedirs(FINAL_VIDEO_DIR, exist_ok=True)

    extracted_audio = extract_audio_from_video(input_video_path, extracted_audio_path)
    
    if extracted_audio:
        segments_for_video_creation = None

        if os.path.exists(editable_json_path):
            print(f"\nDetectado archivo de subtítulos editable: {editable_json_path}. Cargando para usarlo.")
            segments_for_video_creation = load_editable_subtitles_from_json(editable_json_path)
        
        if segments_for_video_creation is None:
            print("\nNo se encontró un archivo de subtítulos editable. Transcribiendo audio y generando JSON...")
            srt_result = transcribe_audio_to_srt(extracted_audio)
            if srt_result:
                save_editable_subtitles_to_json(srt_result["segments"], editable_json_path)
                segments_for_video_creation = load_editable_subtitles_from_json(editable_json_path)
            else:
                print("No se pudo transcribir el audio. Terminando el proceso.")
                exit()

        if segments_for_video_creation:
            print(f"\nSubtítulos listos para procesamiento (pueden ser desde archivo editado o recién generados).")
            create_final_video(segments_for_video_creation)
        else:
            print("No hay segmentos de subtítulos para procesar. Terminando.")
    else:
        print("No se pudo extraer el audio del video. Terminando el proceso.")