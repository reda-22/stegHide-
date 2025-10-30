import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from skimage.metrics import structural_similarity as compare_ssim
import os

# Funzioni (LSB)

def prepare_image_for_embedding(cover, secret):
    if cover is None or secret is None:
        return None, None
    h, w = cover.shape[:2]
    #Qui facciamo il resize della secret, che prenderà le dimensioni della cover
    #Es:se la secret più piccola della cover viene ingrandita fino alle dimensioni della cover
    #L’estrazione funzionerà ma la secret estratta sarà sgranata o con artefatti
    secret_resized = cv2.resize(secret, (w, h), interpolation=cv2.INTER_AREA)
    if len(secret_resized.shape) == 2:
        secret_resized = cv2.cvtColor(secret_resized, cv2.COLOR_GRAY2BGR)
    if len(cover.shape) == 2:
        cover = cv2.cvtColor(cover, cv2.COLOR_GRAY2BGR)
    return cover.astype(np.uint8), secret_resized.astype(np.uint8)


def embed_lsb(cover, secret, bits=2):
    if bits < 1 or bits > 7:
        raise ValueError("bits deve essere tra 1 e 7")
    cover, secret = prepare_image_for_embedding(cover, secret)
    if cover is None:
        return None
    mask_cover = 255 - (2**bits - 1)
    secret_msb = np.right_shift(secret, 8 - bits)
    stego = (cover & mask_cover) | secret_msb
    return stego.astype(np.uint8)


def extract_lsb(stego, bits=2):
    if stego is None:
        return None
    mask = (2**bits - 1)
    extracted = stego & mask
    extracted = np.left_shift(extracted, 8 - bits)
    return extracted.astype(np.uint8)


def cv2_to_pil(img_cv):
    if img_cv is None:
        return None
    if len(img_cv.shape) == 2:
        img = Image.fromarray(img_cv)
    else:
        img = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
    return img


def resize_for_display(pil_img, max_size=(360, 240)):
    if pil_img is None:
        return None
    img = pil_img.copy()
    try:
        img.thumbnail(max_size, Image.Resampling.LANCZOS)
    except AttributeError:
        img.thumbnail(max_size, Image.ANTIALIAS)
    return img


def compute_ssim(img1, img2):
    if img1 is None or img2 is None:
        return None
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    if (h1, w1) != (h2, w2):
        img2 = cv2.resize(img2, (w1, h1), interpolation=cv2.INTER_AREA)
    img1f = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img2f = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    try:
        s = compare_ssim(img1f, img2f, channel_axis=-1, data_range=1.0)
    except TypeError:
        s = compare_ssim(img1f, img2f, multichannel=True, data_range=1.0)
    return float(s)


def pixel_diff_percent(img1, img2):
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_AREA)
    diff = np.sum(img1 != img2)
    total = img1.size
    return (diff / total) * 100


# GUI principale 
class StegoGUI:
    def __init__(self, master):
        self.master = master
        master.title("Steganografia LSB - Demo")

        self.cover = None
        self.secret = None
        self.stego = None
        self.extracted = None
        self.bits = tk.IntVar(value=2)

        frm_top = tk.Frame(master)
        frm_top.pack(fill=tk.X, padx=8, pady=8)

        btn_load_cover = tk.Button(frm_top, text="Carica Cover", command=self.load_cover)
        btn_load_cover.grid(row=0, column=0, padx=4)
        btn_load_secret = tk.Button(frm_top, text="Carica Secret", command=self.load_secret)
        btn_load_secret.grid(row=0, column=1, padx=4)

        tk.Label(frm_top, text="Bit LSB:").grid(row=0, column=2, padx=(16, 4))
        self.slider_bits = tk.Scale(frm_top, from_=1, to=4, orient=tk.HORIZONTAL, variable=self.bits)
        self.slider_bits.grid(row=0, column=3)

        btn_embed = tk.Button(frm_top, text="Embed!", bg="#c9ac6d", command=self.embed)
        btn_embed.grid(row=0, column=4, padx=8)

        btn_extract = tk.Button(frm_top, text="Estrai Secret", command=self.extract)
        btn_extract.grid(row=0, column=5, padx=4)

        btn_save = tk.Button(frm_top, text="Salva Stego", command=self.save_stego)
        btn_save.grid(row=0, column=6, padx=4)

        frm_images = tk.Frame(master)
        frm_images.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self.lbl_cover = tk.Label(frm_images, text="Cover\n(nessuna)", compound=tk.TOP)
        self.lbl_cover.grid(row=0, column=0, padx=8)

        self.lbl_secret = tk.Label(frm_images, text="Secret\n(nessuna)", compound=tk.TOP)
        self.lbl_secret.grid(row=0, column=1, padx=8)

        self.lbl_stego = tk.Label(frm_images, text="Stego\n(nessuna)", compound=tk.TOP)
        self.lbl_stego.grid(row=0, column=2, padx=8)

        frm_log = tk.Frame(master)
        frm_log.pack(fill=tk.BOTH, padx=8, pady=(0, 8))

        lbl_metrics = tk.Label(frm_log, text="Log / Metriche")
        lbl_metrics.pack(anchor=tk.W)

        self.txt_log = tk.Text(frm_log, height=10)
        self.txt_log.pack(fill=tk.BOTH, expand=True)
        self.txt_log.insert(tk.END, "Pronto. Carica due immagini e premi Embed.\n")

    def load_cover(self):
        path = filedialog.askopenfilename(title='Scegli cover', filetypes=[
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("BMP files", "*.bmp"),
            ("TIFF files", "*.tiff"),
            ("All files", "*.*")
        ])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Errore", "Impossibile aprire l'immagine")
            return
        self.cover = img
        self._display_image(img, self.lbl_cover, title=os.path.basename(path))
        self.log(f"Cover caricata: {path} shape={img.shape}")

    def load_secret(self):
        path = filedialog.askopenfilename(title='Scegli secret', filetypes=[
            ("PNG files", "*.png"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("BMP files", "*.bmp"),
            ("TIFF files", "*.tiff"),
            ("All files", "*.*")
        ])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Errore", "Impossibile aprire l'immagine")
            return
        self.secret = img
        self._display_image(img, self.lbl_secret, title=os.path.basename(path))
        self.log(f"Secret caricata: {path} shape={img.shape}")

    def embed(self):
        if self.cover is None or self.secret is None:
            messagebox.showwarning("Attenzione", "Carica prima cover e secret")
            return
        bits = int(self.bits.get())
        self.stego = embed_lsb(self.cover, self.secret, bits=bits)
        if self.stego is None:
            messagebox.showerror("Errore", "Impossibile creare stego")
            return
        self._display_image(self.stego, self.lbl_stego, title=f"Stego (bits={bits})")
        ssim_val = compute_ssim(self.cover, self.stego)
        self.log(f"Embed con {bits} bit. Cover={self.cover.shape}, Secret={self.secret.shape}, Stego={self.stego.shape}. SSIM cover vs stego = {ssim_val:.6f}")

    def extract(self):
        if self.stego is None:
            messagebox.showwarning("Attenzione", "Nessuna immagine stego presente")
            return
        bits = int(self.bits.get())
        self.extracted = extract_lsb(self.stego, bits=bits)
        self._display_image(self.extracted, self.lbl_secret, title=f"Extracted (bits={bits})")
        ssim_val = compute_ssim(self.secret, self.extracted)
        diff_val = pixel_diff_percent(self.secret, self.extracted)
        self.log(f"Estrazione con {bits} bit. Original secret={self.secret.shape}, Extracted={self.extracted.shape}. SSIM secret vs extracted = {ssim_val:.6f}, Pixel difference = {diff_val:.4f}%")

    def save_stego(self):
        if self.stego is None:
            messagebox.showwarning("Attenzione", "Nessuna immagine stego da salvare")
            return
        path = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg *.jpeg')])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        success, enc = cv2.imencode(ext, self.stego)
        if success:
            with open(path, 'wb') as f:
                f.write(enc.tobytes())
            self.log(f"Stego salvata: {path}")
        else:
            messagebox.showerror("Errore", "Salvataggio fallito")

    def _display_image(self, cv_img, widget_label, title=None):
        pil = cv2_to_pil(cv_img)
        disp = resize_for_display(pil, max_size=(360, 240))
        tkimg = ImageTk.PhotoImage(disp)
        widget_label.configure(image=tkimg)
        widget_label.image = tkimg
        if title:
            widget_label.config(text=title)

    def log(self, text):
        self.txt_log.insert(tk.END, text + "\n")
        self.txt_log.see(tk.END)


if __name__ == '__main__':
    root = tk.Tk()
    app = StegoGUI(root)
    root.geometry('1200x700')
    root.mainloop()
    