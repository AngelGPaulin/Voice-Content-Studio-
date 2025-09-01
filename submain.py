import os
import torch
import soundfile as sf
import whisper
import re
import json
import subprocess
from transformers import pipeline

# --- GLOBAL CONFIGURATION ---
project_root = os.path.dirname(os.path.abspath(__file__))
AUDIO_TEMP_DIR = os.path.join(project_root, "audio_temp_Music")
SUBTITLES_DIR = os.path.join(project_root, "subtitles")
VIDEOS_DIR = os.path.join(project_root, "videos")
FINAL_VIDEO_DIR = os.path.join(project_root, "final_video")

input_video_filename = "MusicVideo.mp4"
extracted_audio_filename = "MusicVideo_audio.wav"
output_srt_filename = "MusicVideo_subtitles.srt"
output_video_filename = "MusicVideo_with_subtitles.mp4"
editable_json_filename = "MusicVideo_editable_subtitles.json"

input_video_path = os.path.join(VIDEOS_DIR, input_video_filename)
extracted_audio_path = os.path.join(AUDIO_TEMP_DIR, extracted_audio_filename)
output_srt_path = os.path.join(SUBTITLES_DIR, output_srt_filename)
output_video_path = os.path.join(FINAL_VIDEO_DIR, output_video_filename)
editable_json_path = os.path.join(SUBTITLES_DIR, editable_json_filename)

final_video_size = (1080, 1920)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Usando el dispositivo: {device}")

# --- HUGGING FACE TRANSLATOR CONFIGURATION ---
try:
    huggingface_translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-es", device=0 if device == 'cuda' else -1)
    print("Modelo de Hugging Face Transformers cargado exitosamente (inglés a español).")
except Exception as e:
    print(f"Error al cargar el modelo de Hugging Face Transformers: {e}")
    huggingface_translator = None

# --- HELPER FUNCTIONS ---
def format_timestamp(seconds, always_include_hours=False, decimal_marker=','):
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
    if not text_to_translate.strip():
        return ""
    if huggingface_translator is None:
        print("Advertencia: El traductor de Hugging Face no está disponible. Retornando texto original.")
        return text_to_translate
    try:
        translated_result = huggingface_translator(text_to_translate)
        if translated_result and translated_result[0] and 'translation_text' in translated_result[0]:
            return translated_result[0]['translation_text'].strip()
        print(f"Advertencia: No se encontró 'translation_text' en la respuesta de Hugging Face para: '{text_to_translate}'")
        return text_to_translate
    except Exception as e:
        print(f"Error al traducir con Hugging Face: {e}. Texto original: '{text_to_translate}'")
        return text_to_translate

def save_editable_subtitles_to_json(segments, json_path):
    print(f"\nGuardando subtítulos en formato editable JSON en: {json_path}")
    editable_data = []
    for i, segment in enumerate(segments):
        original_text = segment['text'].strip()
        translated_text = translate_text_with_huggingface(original_text)
        editable_data.append({
            'id': i + 1,
            'start': segment['start'],
            'end': segment['end'],
            'original_text_en': original_text,
            'translated_text_es': translated_text,
            'words': segment.get('words', [])
        })
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(editable_data, f, ensure_ascii=False, indent=4)
        print("Archivo JSON de subtítulos editable guardado exitosamente.")
    except Exception as e:
        print(f"Error al guardar el archivo JSON: {e}")

def load_editable_subtitles_from_json(json_path):
    print(f"\nCargando subtítulos desde el archivo JSON: {json_path}")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print("Archivo JSON de subtítulos cargado exitosamente.")
        return data
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error: {e}. No se pudo cargar el archivo.")
        return None

# --- MAIN FUNCTIONS ---
def extract_audio_from_video(video_file_path, output_audio_file_path):
    print(f"\nExtrayendo audio de: {video_file_path}")
    try:
        os.makedirs(os.path.dirname(output_audio_file_path), exist_ok=True)
        command = [
            "ffmpeg",
            "-i", video_file_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-y",
            output_audio_file_path
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Audio extraído y guardado en: {output_audio_file_path}")
        return output_audio_file_path
    except subprocess.CalledProcessError as e:
        print(f"Error al extraer el audio con FFmpeg: {e}")
        return None
    except Exception as e:
        print(f"Error inesperado: {e}")
        return None

def transcribe_audio_to_srt(audio_file_path):
    print(f"\nIniciando transcripción de audio: {audio_file_path}")
    try:
        model = whisper.load_model("small", device=device)
        result = model.transcribe(audio_file_path, fp16=False, word_timestamps=True)
        os.makedirs(SUBTITLES_DIR, exist_ok=True)
        with open(output_srt_path, "w", encoding="utf-8") as srt_file:
            for i, segment in enumerate(result["segments"]):
                start_time = format_timestamp(segment['start'], always_include_hours=True)
                end_time = format_timestamp(segment['end'], always_include_hours=True)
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
        print(f"\nCreando el video final con subtítulos incrustados.")
        os.makedirs(FINAL_VIDEO_DIR, exist_ok=True)

        temp_ass_path = os.path.join(SUBTITLES_DIR, "temp_subtitles.ass")
        
        ass_header = f"""
[Script Info]
; Script generated by tu-script-python
Title: Subtítulos de video
ScriptType: v4.00+
Collisions: Normal
PlayResX: {final_video_size[0]}
PlayResY: {final_video_size[1]}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ES,Impact,70,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,6,0,2,0,0,850,1
Style: EN,Arial-BoldItalic,35,&H00A9A9A9,&H00A9A9A9,&H00000000,&H00000000,0,1,0,0,100,100,0,0,1,1,0,2,0,0,700,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        with open(temp_ass_path, "w", encoding="utf-8") as ass_file:
            ass_file.write(ass_header)
            
            for segment in segments_to_use:
                start_time_seconds = segment['start']
                end_time_seconds = segment['end']
                
                translated_text = segment.get('translated_text_es', '').strip().replace('\\N', ' ').upper()
                original_text = segment.get('original_text_en', '').strip().replace('\\N', ' ').upper()
                
                start_ass = format_timestamp(start_time_seconds, always_include_hours=True).replace(',', '.')
                end_ass = format_timestamp(end_time_seconds, always_include_hours=True).replace(',', '.')
                
                if translated_text:
                    ass_file.write(f"Dialogue: 0,{start_ass},{end_ass},ES,,0,0,0,,{translated_text}\n")
                if original_text:
                    ass_file.write(f"Dialogue: 0,{start_ass},{end_ass},EN,,0,0,0,,{original_text}\n")

        sanitized_ass_path = temp_ass_path.replace("\\", "/").replace(":", "\\:")
        
        # Comando de FFmpeg con el formato de píxel corregido
        command = [
            "ffmpeg",
            "-i", input_video_path,
            "-filter_complex",
            # Se agrega 'format=yuv420p' para garantizar compatibilidad
            f"[0:v]scale={final_video_size[0]}:{final_video_size[1]},format=yuv420p[v_scaled];"
            f"[v_scaled]colorchannelmixer=aa=0.3[v_darken];"
            f"[v_darken]subtitles='{sanitized_ass_path}'[v_subtitles];"
            f"[v_subtitles]drawtext=fontfile='C\\:/Windows/Fonts/Arial.ttf':text=@lyric.flow_:fontcolor=yellow:fontsize=40:x=(w-text_w)/2:y=h-150[v_final]",
            
            "-map", "[v_final]",
            "-map", "0:a",
            
            "-c:v", "libx264",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "192k",
            "-y",
            output_video_path
        ]
        
        print(f"Comando FFmpeg a ejecutar: {' '.join(command)}")
        
        subprocess.run(command, check=True)
        
        print("\n¡Proceso de creación de video finalizado con éxito!")
    except subprocess.CalledProcess-Error as e:
        print(f"Error de FFmpeg al ejecutar comando: {e}")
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
            print(f"\nDetectado archivo de subtítulos editable: {editable_json_path}.")
            segments_for_video_creation = load_editable_subtitles_from_json(editable_json_path)
        
        if segments_for_video_creation is None:
            print("\nNo se encontró un archivo de subtítulos editable. Transcribiendo audio...")
            srt_result = transcribe_audio_to_srt(extracted_audio)
            if srt_result:
                save_editable_subtitles_to_json(srt_result["segments"], editable_json_path)
                segments_for_video_creation = load_editable_subtitles_from_json(editable_json_path)
            else:
                print("No se pudo transcribir el audio. Terminando el proceso.")
                exit()
        
        if segments_for_video_creation:
            print(f"\nSubtítulos listos para procesamiento.")
            create_final_video(segments_for_video_creation)
        else:
            print("No hay segmentos de subtítulos para procesar. Terminando.")
    else:
        print("No se pudo extraer el audio del video. Terminando el proceso.")