import os
import tkinter as tk
from tkinter import messagebox, filedialog, ttk
from ttkthemes import ThemedTk
import yt_dlp
import threading

# Directorio de descarga por defecto
DEFAULT_DOWNLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")

class VideoDownloaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Descargador de Videos de YouTube")
        self.root.geometry("700x350")
        self.root.resizable(False, False)
        
        # --- Variables de control ---
        self.download_path = tk.StringVar(value=DEFAULT_DOWNLOAD_DIR)
        self.filename = tk.StringVar(value="")
        
        # --- Contenedor principal ---
        main_frame = ttk.Frame(root, padding="20")
        main_frame.pack(expand=True, fill="both")

        # --- Fila 1: URL ---
        ttk.Label(main_frame, text="URL del video:", font=("Arial", 11)).grid(row=0, column=0, sticky="w", pady=5)
        self.url_entry = ttk.Entry(main_frame, width=70, font=("Arial", 10))
        self.url_entry.grid(row=0, column=1, columnspan=2, sticky="ew")

        # --- Fila 2: Ruta de guardado ---
        ttk.Label(main_frame, text="Guardar en:", font=("Arial", 11)).grid(row=1, column=0, sticky="w", pady=5)
        self.path_entry = ttk.Entry(main_frame, textvariable=self.download_path, width=60, font=("Arial", 10))
        self.path_entry.grid(row=1, column=1, sticky="ew")
        self.browse_button = ttk.Button(main_frame, text="Seleccionar Carpeta", command=self.select_download_dir)
        self.browse_button.grid(row=1, column=2, padx=(10, 0), sticky="e")
        
        # --- Fila 3: Nombre del archivo ---
        ttk.Label(main_frame, text="Nombre del archivo:", font=("Arial", 11)).grid(row=2, column=0, sticky="w", pady=5)
        self.filename_entry = ttk.Entry(main_frame, textvariable=self.filename, width=70, font=("Arial", 10))
        self.filename_entry.grid(row=2, column=1, columnspan=2, sticky="ew")

        # --- Fila 4: Botón de descarga ---
        self.download_button = ttk.Button(main_frame, text="Descargar Video", command=self.start_download_thread)
        self.download_button.grid(row=3, column=0, columnspan=3, pady=(20, 10), sticky="ew")

        # --- Fila 5: Barra de progreso y estado ---
        self.progress_bar = ttk.Progressbar(main_frame, orient="horizontal", mode="determinate")
        self.progress_bar.grid(row=4, column=0, columnspan=3, pady=(5, 0), sticky="ew")
        
        self.status_label = ttk.Label(main_frame, text="", font=("Arial", 10, "italic"))
        self.status_label.grid(row=5, column=0, columnspan=3, pady=(5, 0))
        
        # Configurar la expansión de las columnas
        main_frame.grid_columnconfigure(1, weight=1)

    def select_download_dir(self):
        """Abre un diálogo para que el usuario seleccione el directorio de descarga."""
        new_dir = filedialog.askdirectory(initialdir=self.download_path.get())
        if new_dir:
            self.download_path.set(new_dir)

    def start_download_thread(self):
        """Inicia la descarga en un hilo para no congelar la GUI."""
        url = self.url_entry.get()
        if not url:
            self.update_status("Por favor, introduce una URL de YouTube.", "#a63333") # Rojo suave
            return

        # Desactivar widgets y actualizar estado
        self.download_button.config(state="disabled")
        self.browse_button.config(state="disabled")
        self.url_entry.config(state="disabled")
        self.filename_entry.config(state="disabled")

        self.update_status("Preparando descarga...", "#d98c00") # Naranja suave
        self.progress_bar["value"] = 0

        download_thread = threading.Thread(target=self.download_video, args=(url,))
        download_thread.start()

    def download_video(self, url):
        """Función principal de descarga que se ejecuta en el hilo."""
        output_filename = self.filename.get()
        output_dir = self.download_path.get()
        
        if output_filename:
            outtmpl = os.path.join(output_dir, f"{output_filename}.%(ext)s")
        else:
            outtmpl = os.path.join(output_dir, '%(title)s.%(ext)s')

        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': outtmpl,
            'merge_output_format': 'mp4',
            'noplaylist': True,
            'progress_hooks': [self.hook],
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(url, download=False)
                video_title = info_dict.get('title', 'video')
                self.update_status(f"Descargando: '{video_title}'", "#0066cc") # Azul
                ydl.download([url])
            
            # Éxito
            self.update_status(f"¡Descarga de '{video_title}' completada!", "#007a00") # Verde oscuro

        except yt_dlp.utils.DownloadError as e:
            self.update_status("Error en la descarga.", "#a63333")
        except Exception as e:
            self.update_status("Error inesperado.", "#a63333")
        finally:
            # Restaurar el estado de los widgets
            self.download_button.config(state="normal")
            self.browse_button.config(state="normal")
            self.url_entry.config(state="normal")
            self.filename_entry.config(state="normal")
            self.progress_bar["value"] = 0

    def hook(self, d):
        """Hook para actualizar la barra de progreso y el estado."""
        if d['status'] == 'downloading':
            try:
                percent = float(d.get('_percent_str', '0%').replace('%', '').strip())
                speed = d.get('_speed_str', 'N/A')
                
                self.progress_bar["value"] = percent
                self.update_status(f"Descargando... {percent:.1f}% a {speed}", "#0066cc")
                self.root.update_idletasks()

            except (ValueError, KeyError):
                pass
        elif d['status'] == 'finished':
            self.progress_bar["value"] = 100
            self.update_status("Descarga completada, procesando...", "#007a00")
            self.root.update_idletasks()
    
    def update_status(self, message, color):
        """Función para actualizar el estado con un color específico."""
        self.status_label.config(text=message, foreground=color)
        self.root.update()

# --- Punto de entrada principal ---
if __name__ == "__main__":
    root = ThemedTk(theme="arc")
    app = VideoDownloaderApp(root)
    root.mainloop()