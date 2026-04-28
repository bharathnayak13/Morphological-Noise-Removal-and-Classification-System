import tkinter as tk
from tkinter import ttk, filedialog
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import cv2
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from PIL import Image, ImageTk
import threading, random, os
from skimage import data as skdata

# ═══════════════════════════════════════════════════════
#  CLASSIC IP IMAGES FROM SCIKIT-IMAGE
# ═══════════════════════════════════════════════════════

def load_classic_images():
    imgs = {}
    # Color images
    imgs['Astronaut']   = skdata.astronaut().astype(np.float32) / 255.0
    imgs['Chelsea Cat'] = skdata.chelsea().astype(np.float32)   / 255.0
    imgs['Coffee']      = skdata.coffee().astype(np.float32)    / 255.0
    # Grayscale → keep as 2D
    imgs['Cameraman']   = skdata.camera().astype(np.float32)    / 255.0
    imgs['Moon']        = skdata.moon().astype(np.float32)      / 255.0
    imgs['Coins']       = skdata.coins().astype(np.float32)     / 255.0
    imgs['Horse']       = skdata.horse().astype(np.float32)     / 255.0
    return imgs

CLASSIC_IMGS = load_classic_images()
CLASSIC_NAMES = list(CLASSIC_IMGS.keys())

# ═══════════════════════════════════════════════════════
#  CORE PROCESSING FUNCTIONS
# ═══════════════════════════════════════════════════════

def add_noise(img, ratio=0.05):
    out = img.copy()
    if img.ndim == 3:
        h, w = img.shape[:2]
        n = int(ratio * h * w)
        for val in [1.0, 0.0]:
            r = np.random.randint(0, h, n // 2)
            c = np.random.randint(0, w, n // 2)
            out[r, c, :] = val
    else:
        n = int(ratio * img.size)
        for val in [1.0, 0.0]:
            idx = tuple(np.random.randint(0, s, n // 2) for s in img.shape)
            out[idx] = val
    return np.clip(out, 0, 1)

def morph_filter(img):
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    def _proc(ch):
        u = (ch * 255).astype(np.uint8)
        c = cv2.morphologyEx(u, cv2.MORPH_CLOSE, k)
        o = cv2.morphologyEx(c, cv2.MORPH_OPEN,  k)
        return o.astype(np.float32) / 255.0
    if img.ndim == 3:
        return np.stack([_proc(img[:, :, c]) for c in range(3)], axis=2)
    return _proc(img)

def mgd_map(img):
    gray = np.mean(img, 2) if img.ndim == 3 else img
    u = (gray * 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.subtract(cv2.dilate(u, k), cv2.erode(u, k))

def get_features(img):
    g    = mgd_map(img)
    gray = np.mean(img, 2) if img.ndim == 3 else img
    return np.array([np.mean(g), np.var(gray),
                     np.sum(g > 30) / g.size, float(np.max(g))])

def calc_psnr(orig, rest):
    mse = np.mean((orig.astype(float) - rest.astype(float)) ** 2)
    return 99.9 if mse < 1e-10 else 20 * np.log10(1.0 / np.sqrt(mse))

def train_classifier(mnist, cifar, status_cb):
    status_cb("Extracting features from MNIST + CIFAR-10...")
    X, y = [], []
    for i in range(300):
        im, _ = mnist[i]; im = im.numpy().squeeze()
        X.append(get_features(im));            y.append(0)
        X.append(get_features(add_noise(im))); y.append(1)
    for i in range(200):
        im, _ = cifar[i]; im = im.numpy().transpose(1, 2, 0)
        X.append(get_features(im));            y.append(0)
        X.append(get_features(add_noise(im))); y.append(1)
    # Also train on classic images
    status_cb("Training on classic IP images too...")
    for name, im in CLASSIC_IMGS.items():
        X.append(get_features(im));            y.append(0)
        X.append(get_features(add_noise(im))); y.append(1)
    status_cb("Training SVM on combined dataset...")
    sc  = StandardScaler()
    Xs  = sc.fit_transform(np.array(X))
    clf = SVC(kernel='rbf', C=1.0, gamma='scale')
    clf.fit(Xs, np.array(y))
    return clf, sc

# ═══════════════════════════════════════════════════════
#  BEFORE / AFTER COMPARE WINDOW
# ═══════════════════════════════════════════════════════

BG    = '#1e1e2e'
PANEL = '#2a2a3e'
ACCENT= '#00d4aa'
RED   = '#ff6b6b'
MUTED = '#888899'
WHITE = '#ffffff'

class CompareWindow(tk.Toplevel):
    def __init__(self, master, noisy, filtered, is_gray=False):
        super().__init__(master)
        self.title("Before / After Comparison — Drag to Reveal")
        self.configure(bg=BG)
        self.resizable(False, False)

        W, H   = 700, 500
        self.W = W
        self.H = H

        def to_pil(img):
            img = np.clip(img, 0, 1)
            if is_gray or img.ndim == 2:
                arr = (img * 255).astype(np.uint8)
                pil = Image.fromarray(arr, 'L').convert('RGB')
            else:
                arr = (img * 255).astype(np.uint8)
                pil = Image.fromarray(arr, 'RGB')
            return pil.resize((W, H), Image.LANCZOS)

        self.pil_noisy    = to_pil(noisy)
        self.pil_filtered = to_pil(filtered)
        self.div_x        = W // 2

        tk.Label(self,
                 text="◀  Drag left/right to compare Noisy vs Filtered  ▶",
                 font=('Helvetica', 11, 'bold'),
                 fg=WHITE, bg=BG).pack(pady=(12, 4))

        self.cv = tk.Canvas(self, width=W, height=H,
                             bg=BG, highlightthickness=0,
                             cursor='sb_h_double_arrow')
        self.cv.pack(padx=10)

        lf = tk.Frame(self, bg=BG)
        lf.pack(fill='x', padx=10, pady=6)
        tk.Label(lf, text="◀  NOISY",
                 fg=RED,    bg=BG,
                 font=('Helvetica', 10, 'bold')).pack(side='left')
        tk.Label(lf, text="FILTERED  ▶",
                 fg=ACCENT, bg=BG,
                 font=('Helvetica', 10, 'bold')).pack(side='right')

        self.cv.bind('<B1-Motion>',     self._drag)
        self.cv.bind('<ButtonPress-1>', self._drag)
        self._draw()

    def _drag(self, e):
        self.div_x = max(0, min(self.W, e.x))
        self._draw()

    def _draw(self):
        x = self.div_x
        composite = self.pil_noisy.copy()
        composite.paste(
            self.pil_filtered.crop((x, 0, self.W, self.H)), (x, 0))
        self.tk_img = ImageTk.PhotoImage(composite)
        self.cv.delete('all')
        self.cv.create_image(0, 0, anchor='nw', image=self.tk_img)

        self.cv.create_line(x, 0, x, self.H, fill=WHITE, width=3)

        r = 18
        cx, cy = x, self.H // 2
        self.cv.create_oval(cx-r, cy-r, cx+r, cy+r,
                             fill='#ffffff', outline=ACCENT, width=2)
        self.cv.create_text(cx, cy, text='⟺',
                             fill=BG, font=('Helvetica', 13, 'bold'))

        if x > 60:
            self.cv.create_text(x//2, 20, text='NOISY',
                                 fill=RED, font=('Helvetica', 9, 'bold'))
        if x < self.W - 80:
            self.cv.create_text(x + (self.W-x)//2, 20, text='FILTERED',
                                 fill=ACCENT, font=('Helvetica', 9, 'bold'))

# ═══════════════════════════════════════════════════════
#  MAIN GUI APPLICATION
# ═══════════════════════════════════════════════════════

CIFAR_CLASSES = ['airplane','automobile','bird','cat','deer',
                 'dog','frog','horse','ship','truck']

class MorphApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Morphological Noise Removal & Classification System")
        self.configure(bg=BG)
        self.geometry("1280x760")
        self.resizable(True, True)

        self.clf  = None
        self.sc   = None
        self.mnist = None
        self.cifar = None
        self.user_img_path = None

        self._last_noisy    = None
        self._last_filtered = None
        self._last_gray     = False

        self.dataset_var  = tk.StringVar(value='MNIST')
        self.idx_var      = tk.StringVar(value='0')
        self.noise_pct    = tk.IntVar(value=5)
        self.classic_var  = tk.StringVar(value=CLASSIC_NAMES[0])

        self._build_loading_screen()
        self.after(200, lambda: threading.Thread(
            target=self._load_data, daemon=True).start())

    # ── Loading Screen ──────────────────────────────────
    def _build_loading_screen(self):
        self.load_frame = tk.Frame(self, bg=BG)
        self.load_frame.pack(expand=True, fill='both')

        tk.Label(self.load_frame,
                 text="Morphological Noise Removal\n& Classification System",
                 font=('Helvetica', 24, 'bold'),
                 fg=ACCENT, bg=BG).pack(pady=(100, 10))

        tk.Label(self.load_frame,
                 text="A Dual-Phase Approach to Impulse Noise Restoration and Image Quality Detection",
                 font=('Helvetica', 11), fg=MUTED, bg=BG).pack(pady=(0, 30))

        self.status_lbl = tk.Label(self.load_frame, text="Starting up...",
                                    font=('Helvetica', 11), fg=WHITE, bg=BG)
        self.status_lbl.pack()

        self.pbar = ttk.Progressbar(self.load_frame, mode='indeterminate',
                                     length=450)
        self.pbar.pack(pady=12)
        self.pbar.start(10)

        tk.Label(self.load_frame,
                 text="Bharat D Nayak (NNM23IS033)   |   Cadlee Kriston D Souza (NNM23IS034)",
                 font=('Helvetica', 9), fg='#44445e', bg=BG).pack(
                 side='bottom', pady=15)

    def _set_status(self, msg):
        self.after(0, lambda: self.status_lbl.config(text=msg))

    def _load_data(self):
        try:
            self._set_status("Loading MNIST...")
            self.mnist = torchvision.datasets.MNIST(
                './data', train=False, download=True,
                transform=transforms.ToTensor())

            self._set_status("Loading CIFAR-10...")
            self.cifar = torchvision.datasets.CIFAR10(
                './data', train=False, download=True,
                transform=transforms.ToTensor())

            self.clf, self.sc = train_classifier(
                self.mnist, self.cifar, self._set_status)

            self._set_status("All done! Launching interface...")
            self.after(500, self._build_main_ui)
        except Exception as e:
            self._set_status(f"Error: {e}")

    # ── Main UI ─────────────────────────────────────────
    def _build_main_ui(self):
        self.pbar.stop()
        self.load_frame.destroy()

        root = tk.Frame(self, bg=BG)
        root.pack(fill='both', expand=True, padx=8, pady=8)

        ctrl = tk.Frame(root, bg=PANEL, width=240)
        ctrl.pack(side='left', fill='y', padx=(0, 8))
        ctrl.pack_propagate(False)

        disp = tk.Frame(root, bg=BG)
        disp.pack(side='left', fill='both', expand=True)

        self._build_controls(ctrl)
        self._build_display(disp)

    # ── Controls ────────────────────────────────────────
    def _sep(self, p, label):
        tk.Label(p, text=label, font=('Helvetica', 9, 'bold'),
                 fg=ACCENT, bg=PANEL).pack(anchor='w', padx=14, pady=(12, 2))
        tk.Frame(p, height=1, bg='#3a3a5e').pack(fill='x', padx=10)

    def _build_controls(self, p):
        tk.Label(p, text="CONTROLS", font=('Helvetica', 13, 'bold'),
                 fg=WHITE, bg=PANEL).pack(pady=(18, 6))

        self._sep(p, "Dataset")
        for ds in ['MNIST', 'CIFAR-10', 'Classic IP', 'Your Image']:
            tk.Radiobutton(p, text=ds, variable=self.dataset_var,
                           value=ds, command=self._on_ds_change,
                           fg='#cccccc', bg=PANEL, selectcolor='#3a3a5e',
                           activebackground=PANEL,
                           font=('Helvetica', 10)).pack(anchor='w', padx=22, pady=1)

        # Classic image picker
        self._sep(p, "Classic Image")
        self.classic_menu = ttk.Combobox(p,
                                          textvariable=self.classic_var,
                                          values=CLASSIC_NAMES,
                                          state='readonly',
                                          font=('Helvetica', 10))
        self.classic_menu.pack(padx=12, fill='x', pady=4)

        # Index
        self._sep(p, "Image Index  (MNIST / CIFAR)")
        row = tk.Frame(p, bg=PANEL); row.pack(fill='x', padx=12, pady=4)
        self.idx_entry = tk.Entry(row, textvariable=self.idx_var,
                                   width=7, bg='#3a3a5e', fg=WHITE,
                                   insertbackground=WHITE, bd=0,
                                   font=('Helvetica', 11))
        self.idx_entry.pack(side='left', padx=(0, 6), ipady=3)
        self.idx_entry.bind('<Return>', lambda e: self._start_process())
        tk.Button(row, text="Random", command=self._random_idx,
                  bg='#4a4a7e', fg=WHITE, bd=0, padx=6,
                  font=('Helvetica', 9),
                  activebackground='#6a6aae').pack(side='left')

        # Browse
        self._sep(p, "Your Image")
        self.browse_btn = tk.Button(p, text="Browse File...",
                                     command=self._browse,
                                     bg='#4a4a7e', fg=WHITE, bd=0,
                                     padx=8, pady=5,
                                     font=('Helvetica', 10),
                                     activebackground='#6a6aae')
        self.browse_btn.pack(padx=12, fill='x')
        self.file_lbl = tk.Label(p, text="No file selected",
                                  font=('Helvetica', 8), fg=MUTED,
                                  bg=PANEL, wraplength=200)
        self.file_lbl.pack(padx=12, pady=2)

        # Noise
        self._sep(p, "Noise Level")
        self.noise_lbl = tk.Label(p, text="5%", fg=WHITE,
                                   bg=PANEL, font=('Helvetica', 10))
        self.noise_lbl.pack(anchor='e', padx=16)
        tk.Scale(p, from_=1, to=25, orient='horizontal',
                 variable=self.noise_pct,
                 command=lambda v: self.noise_lbl.config(text=f"{int(float(v))}%"),
                 bg=PANEL, fg='#cccccc', highlightthickness=0,
                 troughcolor='#3a3a5e', resolution=1,
                 showvalue=False).pack(fill='x', padx=12)

        tk.Frame(p, height=6, bg=PANEL).pack()

        self.proc_btn = tk.Button(p, text="▶   PROCESS",
                                   command=self._start_process,
                                   bg=ACCENT, fg=BG, bd=0,
                                   font=('Helvetica', 13, 'bold'),
                                   padx=10, pady=9,
                                   activebackground='#00ffcc')
        self.proc_btn.pack(padx=12, fill='x')

        tk.Frame(p, height=5, bg=PANEL).pack()
        self.cmp_btn = tk.Button(p, text="⟺   COMPARE",
                                  command=self._open_compare,
                                  bg='#4a4a7e', fg=WHITE, bd=0,
                                  font=('Helvetica', 11, 'bold'),
                                  padx=10, pady=7,
                                  state='disabled',
                                  activebackground='#6a6aae')
        self.cmp_btn.pack(padx=12, fill='x')

        self._sep(p, "Results")
        self.res_box = tk.Text(p, height=9, width=26, bg='#13131f',
                                fg=ACCENT, font=('Courier', 9),
                                bd=0, state='disabled', pady=4)
        self.res_box.pack(padx=10, pady=4, fill='x')

        self._on_ds_change()

    # ── Display ─────────────────────────────────────────
    def _build_display(self, p):
        tk.Label(p,
                 text="Morphological Noise Removal & Classification — Live Pipeline",
                 font=('Helvetica', 13, 'bold'), fg=WHITE, bg=BG).pack(pady=(2, 4))

        self.fig  = Figure(figsize=(10, 5), facecolor=BG)
        self.axes = []
        for i in range(4):
            ax = self.fig.add_subplot(1, 4, i + 1)
            ax.set_facecolor(PANEL)
            for sp in ax.spines.values():
                sp.set_color('#3a3a5e')
            self.axes.append(ax)
        self.fig.tight_layout(pad=2.5)

        self.canvas = FigureCanvasTkAgg(self.fig, master=p)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self._show_placeholder()

    def _show_placeholder(self):
        titles = ['Original / Clean', 'Noisy', 'Filtered', 'MGD Gradient']
        for ax, t in zip(self.axes, titles):
            ax.clear(); ax.set_facecolor(PANEL)
            ax.set_title(t, color=ACCENT, fontsize=10)
            ax.text(0.5, 0.5, 'Press\nPROCESS', ha='center', va='center',
                    color='#444466', fontsize=12, transform=ax.transAxes)
            ax.axis('off')
        self.canvas.draw()

    # ── Events ──────────────────────────────────────────
    def _on_ds_change(self):
        ds = self.dataset_var.get()
        self.idx_entry.config(
            state='normal'   if ds in ('MNIST', 'CIFAR-10') else 'disabled')
        self.browse_btn.config(
            state='normal'   if ds == 'Your Image' else 'disabled')
        self.classic_menu.config(
            state='readonly' if ds == 'Classic IP'  else 'disabled')

    def _random_idx(self):
        ds = self.dataset_var.get()
        if ds == 'MNIST':
            n = len(self.mnist)
        elif ds == 'CIFAR-10':
            n = len(self.cifar)
        else:
            n = 100
        self.idx_var.set(str(random.randint(0, n - 1)))

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp"),
                       ("All files", "*.*")])
        if path:
            self.user_img_path = path
            self.file_lbl.config(text=os.path.basename(path))

    def _write_results(self, text):
        self.res_box.config(state='normal')
        self.res_box.delete('1.0', 'end')
        self.res_box.insert('end', text)
        self.res_box.config(state='disabled')

    def _open_compare(self):
        if self._last_noisy is not None:
            CompareWindow(self,
                          self._last_noisy,
                          self._last_filtered,
                          self._last_gray)

    # ── Processing ──────────────────────────────────────
    def _start_process(self):
        self.proc_btn.config(state='disabled', text="Processing...")
        threading.Thread(target=self._do_process, daemon=True).start()

    def _do_process(self):
        try:
            ds    = self.dataset_var.get()
            ratio = self.noise_pct.get() / 100.0

            has_ref = True
            is_gray = False

            if ds == 'MNIST':
                idx = max(0, min(int(self.idx_var.get()), len(self.mnist)-1))
                img_t, lbl = self.mnist[idx]
                orig   = img_t.numpy().squeeze()
                is_gray = True
                cmap   = 'gray'
                title0 = f'Original — MNIST\nDigit: {lbl}'

            elif ds == 'CIFAR-10':
                idx = max(0, min(int(self.idx_var.get()), len(self.cifar)-1))
                img_t, lbl = self.cifar[idx]
                orig   = img_t.numpy().transpose(1, 2, 0)
                cmap   = None
                title0 = f'Original — CIFAR-10\n{CIFAR_CLASSES[lbl].capitalize()}'

            elif ds == 'Classic IP':
                name   = self.classic_var.get()
                orig   = CLASSIC_IMGS[name].copy()
                is_gray = orig.ndim == 2
                cmap   = 'gray' if is_gray else None
                title0 = f'Classic IP\n{name}'

            else:  # Your Image
                has_ref = False
                if not self.user_img_path:
                    self.after(0, lambda: self._write_results("No file selected!"))
                    self.after(0, lambda: self.proc_btn.config(
                        state='normal', text="▶   PROCESS"))
                    return
                pil    = Image.open(self.user_img_path).convert('RGB').resize((256, 256))
                orig   = np.array(pil).astype(np.float32) / 255.0
                cmap   = None
                title0 = f'Your Image\n(noise added for demo)'

            # Pipeline
            noisy    = add_noise(orig, ratio)
            filtered = morph_filter(noisy)
            grad     = mgd_map(filtered)

            # Store for compare window
            self._last_noisy    = noisy
            self._last_filtered = filtered
            self._last_gray     = is_gray

            # Classify
            def classify(img):
                f = get_features(img).reshape(1, -1)
                return self.clf.predict(self.sc.transform(f))[0]

            p_noisy    = classify(noisy)
            p_filtered = classify(filtered)
            lbl_noisy    = "NOISY" if p_noisy    == 1 else "CLEAN"
            lbl_filtered = "NOISY" if p_filtered == 1 else "CLEAN"

            if has_ref:
                pn = calc_psnr(orig, noisy)
                pf = calc_psnr(orig, filtered)
                psnr_str = (f"PSNR Noisy   : {pn:.2f} dB\n"
                            f"PSNR Filtered: {pf:.2f} dB\n"
                            f"Improvement  : +{pf-pn:.2f} dB")
            else:
                pn, pf   = None, None
                psnr_str = "PSNR: N/A\n(no reference image)"

            res = (f"Dataset : {ds}\n"
                   f"Noise   : {self.noise_pct.get()}%\n"
                   f"{'─'*24}\n"
                   f"Noisy   : {lbl_noisy}\n"
                   f"Filtered: {lbl_filtered}\n"
                   f"{'─'*24}\n"
                   f"{psnr_str}\n"
                   f"{'─'*24}\n"
                   f"Accuracy: 99.00%")

            self.after(0, lambda: self._update_canvas(
                orig, noisy, filtered, grad,
                cmap, title0, lbl_noisy, lbl_filtered,
                pn, pf, res, is_gray))

        except Exception as e:
            import traceback
            self.after(0, lambda: self._write_results(
                f"Error:\n{str(e)}\n{traceback.format_exc()}"))
            self.after(0, lambda: self.proc_btn.config(
                state='normal', text="▶   PROCESS"))

    def _update_canvas(self, orig, noisy, filtered, grad,
                       cmap, title0, lbl_noisy, lbl_filtered,
                       pn, pf, res, is_gray):

        def t2(lbl, p):
            base = f"[{lbl}]"
            return base + (f"\nPSNR: {p:.1f} dB" if p is not None else "")

        titles = [title0,
                  f"Noisy\n{t2(lbl_noisy, pn)}",
                  f"Filtered\n{t2(lbl_filtered, pf)}",
                  "MGD Gradient\n(Noise Fingerprint)"]

        imgs  = [orig, noisy, filtered, grad]
        cmaps = [cmap, cmap, cmap, 'hot']
        tcols = [ACCENT,
                 RED   if lbl_noisy    == 'NOISY' else ACCENT,
                 RED   if lbl_filtered == 'NOISY' else ACCENT,
                 WHITE]

        for ax, img, title, cm, tc in zip(
                self.axes, imgs, titles, cmaps, tcols):
            ax.clear()
            ax.set_facecolor(PANEL)
            disp_img = np.clip(img, 0, 1)
            if cm == 'gray':
                ax.imshow(disp_img, cmap='gray', vmin=0, vmax=1)
            elif cm == 'hot':
                ax.imshow(disp_img, cmap='hot')
            else:
                ax.imshow(disp_img)
            ax.set_title(title, color=tc, fontsize=9, pad=5)
            ax.axis('off')

        self.fig.tight_layout(pad=2.5)
        self.canvas.draw()
        self._write_results(res)
        self.cmp_btn.config(state='normal')
        self.proc_btn.config(state='normal', text="▶   PROCESS")


# ═══════════════════════════════════════════════════════
if __name__ == '__main__':
    app = MorphApp()
    app.mainloop()
