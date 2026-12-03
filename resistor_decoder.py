#!/usr/bin/env python3
"""
Resistor Colour Code Decoder (image based) - Python + OpenCV + Tkinter
Works on Kali Linux (or any Debian-based distro).

Usage:   python3 resistor_decoder.py [optional_image.jpg]

How it works
1. Load a photo of a resistor.
2. Drag a rectangle over the resistor BODY (not the metal leads).
3. Press "Decode". The program scans a thin strip through the middle of
   the body, removes the body colour, and finds the coloured bands.
4. Detected colours appear in drop-downs - fix any wrong one by hand and the
   result updates instantly.
"""

import sys
import numpy as np
import cv2

# --------------------------------------------------------------------------
# Resistor colour-code tables
# --------------------------------------------------------------------------
DIGIT = {"black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4,
         "green": 5, "blue": 6, "violet": 7, "grey": 8, "white": 9}

MULTIPLIER = {"black": 1, "brown": 10, "red": 100, "orange": 1e3,
              "yellow": 1e4, "green": 1e5, "blue": 1e6, "violet": 1e7,
              "grey": 1e8, "white": 1e9, "gold": 0.1, "silver": 0.01}

TOLERANCE = {"brown": 1, "red": 2, "green": 0.5, "blue": 0.25,
             "violet": 0.1, "grey": 0.05, "gold": 5, "silver": 10}

ALL_COLOURS = ["black", "brown", "red", "orange", "yellow", "green", "blue",
               "violet", "grey", "white", "gold", "silver"]

SWATCH = {"black": "#111111", "brown": "#7b4a1e", "red": "#d62828",
          "orange": "#f77f00", "yellow": "#f4d03f", "green": "#2e9e44",
          "blue": "#1f5fbf", "violet": "#7d3cb5", "grey": "#8a8a8a",
          "white": "#f5f5f5", "gold": "#c9a227", "silver": "#c0c0c0"}


# --------------------------------------------------------------------------
# Value calculation
# --------------------------------------------------------------------------
def format_ohms(value):
    if value >= 1e9:
        s, u = value / 1e9, "GΩ"
    elif value >= 1e6:
        s, u = value / 1e6, "MΩ"
    elif value >= 1e3:
        s, u = value / 1e3, "kΩ"
    else:
        s, u = value, "Ω"
    return f"{s:.4g} {u}"


def calculate(bands):
    """bands: list of 3, 4 or 5 colour names. Returns (text, ohms, tol) or
    raises ValueError with a readable message."""
    n = len(bands)
    if n not in (3, 4, 5):
        raise ValueError("Need 3, 4 or 5 bands")

    if n == 3:                      # d1 d2 multiplier  (tolerance 20 %)
        digits, mult, tol = bands[:2], bands[2], 20
    elif n == 4:                    # d1 d2 multiplier tolerance
        digits, mult = bands[:2], bands[2]
        if bands[3] not in TOLERANCE:
            raise ValueError(f"'{bands[3]}' is not a valid tolerance colour")
        tol = TOLERANCE[bands[3]]
    else:                           # d1 d2 d3 multiplier tolerance
        digits, mult = bands[:3], bands[3]
        if bands[4] not in TOLERANCE:
            raise ValueError(f"'{bands[4]}' is not a valid tolerance colour")
        tol = TOLERANCE[bands[4]]

    num = 0
    for c in digits:
        if c not in DIGIT:
            raise ValueError(f"'{c}' cannot be a digit band")
        num = num * 10 + DIGIT[c]
    ohms = num * MULTIPLIER[mult]
    return f"{format_ohms(ohms)}  ±{tol:g}%", ohms, tol


# --------------------------------------------------------------------------
# Image processing
# --------------------------------------------------------------------------
def classify_hsv(h, s, v):
    """Map one OpenCV HSV pixel (H 0-179, S/V 0-255) to a colour name."""
    if v < 55:
        return "black"
    if s < 45:                                   # unsaturated -> grey family
        if v > 200:
            return "white"
        if v > 150:
            return "silver"
        return "grey"
    if h <= 3 or h >= 165:                       # true red hue
        return "red" if v >= 150 else "brown"    # dark red -> brown
    if h <= 9:                                   # red-brown zone
        return "red" if v >= 185 else "brown"
    if h <= 17:                                  # brown / orange zone
        return "orange" if (h >= 10 and v >= 185) else "brown"
    if h <= 24:                                  # gold (or dark brown)
        return "brown" if v < 100 else "gold"
    if h <= 35:                                  # yellow / gold
        return "yellow" if (s >= 150 and v >= 190) else "gold"
    if h <= 88:
        return "green"
    if h <= 125:
        return "blue"
    return "violet"


def estimate_body(hsv_cols):
    """Most common colour across the columns = resistor body colour."""
    h, s, v = hsv_cols[:, 0], hsv_cols[:, 1], hsv_cols[:, 2]
    key = (h // 12) * 100 + (s // 64) * 10 + (v // 64)
    vals, counts = np.unique(key, return_counts=True)
    best = vals[np.argmax(counts)]
    return np.median(hsv_cols[key == best], axis=0)


def detect_bands(roi_bgr):
    """Return (list_of_colour_names, list_of_(start_x,end_x)) for the ROI.
    The ROI should be horizontal and contain only the resistor body."""
    roi = cv2.GaussianBlur(roi_bgr, (5, 5), 0)
    h, w = roi.shape[:2]
    if w < 20 or h < 5:
        return [], []

    # thin strip through the middle of the body (avoids shadow / highlights)
    y0, y1 = int(h * 0.40), max(int(h * 0.60), int(h * 0.40) + 1)
    strip = roi[y0:y1]
    col_bgr = np.median(strip, axis=0).astype(np.uint8)          # (w, 3)
    col_hsv = cv2.cvtColor(col_bgr.reshape(1, -1, 3),
                           cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)

    # ignore 4 % at each end (rounded ends / leads)
    margin = max(2, int(w * 0.04))
    body = estimate_body(col_hsv[margin:w - margin])

    # a column is "body" if its colour is close to the body colour
    dh = np.minimum(abs(col_hsv[:, 0] - body[0]),
                    180 - abs(col_hsv[:, 0] - body[0]))
    ds = abs(col_hsv[:, 1] - body[1])
    dv = abs(col_hsv[:, 2] - body[2])
    is_body = (dh < 10) & (ds < 55) & (dv < 55)

    labels = [None if (is_body[i] or i < margin or i >= w - margin)
              else classify_hsv(*col_hsv[i]) for i in range(w)]

    # run-length grouping
    runs, start = [], 0
    for i in range(1, w + 1):
        if i == w or labels[i] != labels[start]:
            if labels[start] is not None:
                runs.append([labels[start], start, i - 1])
            start = i

    # merge runs of the same colour separated by a tiny gap, drop thin noise
    merged = []
    for r in runs:
        if merged and merged[-1][0] == r[0] and r[1] - merged[-1][2] <= 3:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    min_w = max(3, int(w * 0.018))
    merged = [r for r in merged if r[2] - r[1] + 1 >= min_w]

    # keep the widest bands if more than 5 (noise), preserve left->right order
    if len(merged) > 5:
        keep = sorted(sorted(merged, key=lambda r: r[2] - r[1], reverse=True)[:5],
                      key=lambda r: r[1])
        merged = keep

    names = [r[0] for r in merged]
    spans = [(r[1], r[2]) for r in merged]

    # gold / silver should be the LAST band -> flip if found at the start
    if len(names) >= 3 and names[0] in ("gold", "silver") \
            and names[-1] not in ("gold", "silver"):
        names.reverse()
        spans = [(w - 1 - b, w - 1 - a) for a, b in reversed(spans)][::-1]
        spans = sorted(spans)
    return names, spans


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
def run_gui(initial_image=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    # ---- theme -----------------------------------------------------------
    BG, CARD, CARD2 = "#0a0f1c", "#131b30", "#1b2642"
    FG, MUTED = "#e8eefb", "#8a9bbd"
    ACCENT, ACCENT_DK, GOOD, BAD = "#22d3ee", "#0e9fbd", "#34d399", "#f87171"
    FONT = "Helvetica"
    CANVAS_W, CANVAS_H = 640, 410

    class HoverButton(tk.Button):
        def __init__(self, parent, text, command, primary=False):
            self.base = ACCENT if primary else CARD2
            self.hover = "#67e8f9" if primary else "#27365e"
            super().__init__(parent, text=text, command=command, bd=0,
                             relief="flat", cursor="hand2",
                             bg=self.base, activebackground=self.hover,
                             fg="#04222a" if primary else FG,
                             activeforeground="#04222a" if primary else FG,
                             font=(FONT, 10, "bold"), padx=14, pady=7)
            self.bind("<Enter>", lambda e: self.configure(bg=self.hover))
            self.bind("<Leave>", lambda e: self.configure(bg=self.base))

    def card(parent, title):
        outer = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground="#22305a")
        tk.Label(outer, text=title.upper(), bg=CARD, fg=MUTED,
                 font=(FONT, 8, "bold")).pack(anchor="w", padx=14, pady=(10, 4))
        inner = tk.Frame(outer, bg=CARD)
        inner.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        return outer, inner

    class App:
        def __init__(self, root):
            self.root = root
            root.title("Resistor Colour Code Decoder")
            root.configure(bg=BG)
            root.resizable(False, False)

            self.img = None            # BGR numpy image
            self.scale = 1.0
            self.roi = None            # (x0, y0, x1, y1) in image coords
            self.drag_start = None
            self.rect_id = None
            self.tk_img = None
            self.tk_roi = None

            self.setup_styles()

            # ---- header
            head = tk.Frame(root, bg=BG)
            head.pack(fill="x", padx=18, pady=(14, 8))
            tk.Label(head, text="▮▮▮ ", bg=BG, fg=ACCENT,
                     font=(FONT, 16, "bold")).pack(side="left")
            tk.Label(head, text="Resistor Decoder", bg=BG, fg=FG,
                     font=(FONT, 18, "bold")).pack(side="left")
            tk.Label(head, text="   image → colour bands → ohms", bg=BG,
                     fg=MUTED, font=(FONT, 10)).pack(side="left", pady=(6, 0))

            body = tk.Frame(root, bg=BG)
            body.pack(padx=18, pady=(0, 16))

            # ---- left column: image
            left_card, left = card(body, "Resistor image")
            left_card.grid(row=0, column=0, sticky="n", padx=(0, 14))
            self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H,
                                    bg="#070b15", highlightthickness=0,
                                    cursor="crosshair")
            self.canvas.pack()
            self.canvas.bind("<ButtonPress-1>", self.on_press)
            self.canvas.bind("<B1-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-1>", self.on_release)
            self.draw_placeholder()

            bar = tk.Frame(left, bg=CARD)
            bar.pack(fill="x", pady=(10, 6))
            HoverButton(bar, "📂  Open Image", self.open_image).pack(side="left")
            HoverButton(bar, "⟳  Rotate", self.rotate).pack(side="left", padx=6)
            HoverButton(bar, "✕  Clear", self.clear_roi).pack(side="left")
            HoverButton(bar, "⚡  Decode", self.decode,
                        primary=True).pack(side="right")

            self.status = tk.StringVar(
                value="Open an image, then drag a box over the resistor body.")
            tk.Label(left, textvariable=self.status, bg=CARD, fg=MUTED,
                     wraplength=CANVAS_W, justify="left",
                     font=(FONT, 9)).pack(anchor="w")

            # ---- right column
            right = tk.Frame(body, bg=BG)
            right.grid(row=0, column=1, sticky="n")

            # result card
            res_card, res = card(right, "Result")
            res_card.pack(fill="x")
            stats = tk.Frame(res, bg=CARD)
            stats.pack(fill="x")
            box1 = tk.Frame(stats, bg=CARD2)
            box1.pack(side="left", fill="both", expand=True, padx=(0, 6))
            tk.Label(box1, text="Resistance", bg=CARD2, fg=MUTED,
                     font=(FONT, 9)).pack(anchor="w", padx=12, pady=(8, 0))
            self.value_var = tk.StringVar(value="—")
            self.value_lbl = tk.Label(box1, textvariable=self.value_var,
                                      bg=CARD2, fg=ACCENT,
                                      font=(FONT, 26, "bold"))
            self.value_lbl.pack(anchor="w", padx=12, pady=(0, 8))
            box2 = tk.Frame(stats, bg=CARD2)
            box2.pack(side="left", fill="both", padx=(6, 0))
            tk.Label(box2, text="Tolerance", bg=CARD2, fg=MUTED,
                     font=(FONT, 9)).pack(anchor="w", padx=12, pady=(8, 0))
            self.tol_var = tk.StringVar(value="—")
            tk.Label(box2, textvariable=self.tol_var, bg=CARD2, fg=GOOD,
                     font=(FONT, 26, "bold")).pack(anchor="w", padx=12,
                                                   pady=(0, 8))
            self.range_var = tk.StringVar(value="")
            tk.Label(res, textvariable=self.range_var, bg=CARD, fg=MUTED,
                     font=(FONT, 9)).pack(anchor="w", pady=(8, 0))

            # resistor drawing card
            pic_card, pic = card(right, "Resistor")
            pic_card.pack(fill="x", pady=(12, 0))
            self.pic = tk.Canvas(pic, width=360, height=90, bg=CARD,
                                 highlightthickness=0)
            self.pic.pack()

            # bands card
            band_card, band = card(right, "Bands")
            band_card.pack(fill="x", pady=(12, 0))
            row = tk.Frame(band, bg=CARD)
            row.pack(anchor="w")
            tk.Label(row, text="Number of bands", bg=CARD, fg=FG,
                     font=(FONT, 10)).pack(side="left", padx=(0, 10))
            self.nbands = tk.IntVar(value=4)
            for n in (3, 4, 5):
                ttk.Radiobutton(row, text=str(n), value=n,
                                variable=self.nbands, style="Dark.TRadiobutton",
                                command=self.refresh_slots).pack(side="left",
                                                                 padx=5)
            self.slot_vars, self.slot_boxes, self.slot_sw = [], [], []
            grid = tk.Frame(band, bg=CARD)
            grid.pack(anchor="w", pady=(10, 0))
            for i in range(5):
                var = tk.StringVar(value="")
                tk.Label(grid, text=f"Band {i + 1}", bg=CARD, fg=MUTED,
                         font=(FONT, 9), width=7, anchor="w").grid(
                             row=i, column=0, pady=3)
                box = ttk.Combobox(grid, textvariable=var, width=12,
                                   values=ALL_COLOURS, state="readonly",
                                   style="Dark.TCombobox")
                box.grid(row=i, column=1, padx=6)
                sw = tk.Canvas(grid, width=24, height=24, bg=CARD,
                               highlightthickness=0)
                dot = sw.create_oval(2, 2, 22, 22, fill=CARD2,
                                     outline="#2d3b66", width=2)
                sw.grid(row=i, column=2)
                box.bind("<<ComboboxSelected>>", lambda e: self.update_result())
                self.slot_vars.append(var)
                self.slot_boxes.append(box)
                self.slot_sw.append((sw, dot))

            # detected region preview card
            prev_card, prev = card(right, "Detected region")
            prev_card.pack(fill="x", pady=(12, 0))
            self.preview = tk.Canvas(prev, width=360, height=90, bg="#070b15",
                                     highlightthickness=0)
            self.preview.pack()

            root.bind("<Control-o>", lambda e: self.open_image())
            root.bind("<Return>", lambda e: self.decode())

            self.refresh_slots()
            if initial_image:
                self.load(initial_image)

        # ---------- styling ----------
        def setup_styles(self):
            st = ttk.Style()
            st.theme_use("clam")
            st.configure("Dark.TCombobox", fieldbackground=CARD2,
                         background=CARD2, foreground=FG, arrowcolor=ACCENT,
                         bordercolor="#2d3b66", lightcolor=CARD2,
                         darkcolor=CARD2, selectbackground=CARD2,
                         selectforeground=FG, padding=4)
            st.map("Dark.TCombobox",
                   fieldbackground=[("readonly", CARD2), ("disabled", CARD)],
                   foreground=[("disabled", "#44506f")],
                   background=[("active", "#27365e")])
            st.configure("Dark.TRadiobutton", background=CARD, foreground=FG,
                         indicatorcolor=CARD2, font=(FONT, 10))
            st.map("Dark.TRadiobutton",
                   background=[("active", CARD)],
                   indicatorcolor=[("selected", ACCENT)])
            self.root.option_add("*TCombobox*Listbox.background", CARD2)
            self.root.option_add("*TCombobox*Listbox.foreground", FG)
            self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DK)
            self.root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

        # ---------- image loading ----------
        def draw_placeholder(self):
            self.canvas.delete("all")
            self.canvas.create_text(CANVAS_W // 2, CANVAS_H // 2 - 14,
                                    text="📷", fill="#2d3b66",
                                    font=(FONT, 42))
            self.canvas.create_text(CANVAS_W // 2, CANVAS_H // 2 + 36,
                                    text="Open an image to begin  (Ctrl+O)",
                                    fill=MUTED, font=(FONT, 12))

        def open_image(self):
            path = filedialog.askopenfilename(
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                           ("All files", "*.*")])
            if path:
                self.load(path)

        def load(self, path):
            img = cv2.imread(path)
            if img is None:
                messagebox.showerror("Error", f"Cannot read image:\n{path}")
                return
            self.img = img
            self.roi = None
            self.show_image()
            self.status.set("Drag a box over the resistor BODY, then press Decode.")

        def rotate(self):
            if self.img is None:
                return
            self.img = cv2.rotate(self.img, cv2.ROTATE_90_CLOCKWISE)
            self.roi = None
            self.show_image()

        def show_image(self):
            h, w = self.img.shape[:2]
            self.scale = min(CANVAS_W / w, CANVAS_H / h)
            disp = cv2.resize(self.img, (int(w * self.scale), int(h * self.scale)))
            disp = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
            self.tk_img = ImageTk.PhotoImage(Image.fromarray(disp))
            self.canvas.delete("all")
            self.canvas.create_image(CANVAS_W // 2, CANVAS_H // 2,
                                     anchor="center", image=self.tk_img)
            self.off_x = (CANVAS_W - disp.shape[1]) // 2
            self.off_y = (CANVAS_H - disp.shape[0]) // 2
            self.rect_id = None

        # ---------- ROI selection ----------
        def on_press(self, e):
            if self.img is None:
                return
            self.drag_start = (e.x, e.y)
            if self.rect_id:
                self.canvas.delete(self.rect_id)
            self.rect_id = self.canvas.create_rectangle(
                e.x, e.y, e.x, e.y, outline=ACCENT, width=2, dash=(6, 3))

        def on_drag(self, e):
            if self.drag_start and self.rect_id:
                x0, y0 = self.drag_start
                self.canvas.coords(self.rect_id, x0, y0, e.x, e.y)

        def on_release(self, e):
            if not self.drag_start:
                return
            x0, y0 = self.drag_start
            x1, y1 = e.x, e.y
            self.drag_start = None
            if abs(x1 - x0) < 10 or abs(y1 - y0) < 5:
                return
            H, W = self.img.shape[:2]
            xa, xb = sorted((x0 - self.off_x, x1 - self.off_x))
            ya, yb = sorted((y0 - self.off_y, y1 - self.off_y))
            self.roi = (max(0, int(xa / self.scale)), max(0, int(ya / self.scale)),
                        min(W, int(xb / self.scale)), min(H, int(yb / self.scale)))
            self.status.set("Region selected. Press Decode (or Enter).")

        def clear_roi(self):
            self.roi = None
            if self.img is not None:
                self.show_image()
                self.status.set("Selection cleared (whole image will be used).")

        # ---------- decoding ----------
        def decode(self):
            if self.img is None:
                messagebox.showinfo("No image", "Open an image first.")
                return
            if self.roi and self.roi[2] > self.roi[0] and self.roi[3] > self.roi[1]:
                x0, y0, x1, y1 = self.roi
                roi = self.img[y0:y1, x0:x1]
            else:
                roi = self.img
            if roi.shape[0] > roi.shape[1]:        # keep resistor horizontal
                roi = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)

            names, spans = detect_bands(roi)
            self.draw_preview(roi, spans)
            if len(names) < 3:
                self.status.set(
                    f"Found only {len(names)} band(s). Select the resistor body "
                    "more tightly, rotate the image, or set bands manually.")
            else:
                self.status.set(f"Detected {len(names)} bands. "
                                "Fix any wrong colour in the drop-downs.")
            n = min(max(len(names), 3), 5)
            self.nbands.set(n)
            for i in range(5):
                self.slot_vars[i].set(names[i] if i < len(names) else "")
            self.refresh_slots()

        def draw_preview(self, roi, spans):
            pw, ph = 360, 90
            h, w = roi.shape[:2]
            s = min(pw / w, ph / h)
            small = cv2.resize(roi, (max(1, int(w * s)), max(1, int(h * s))))
            small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            self.tk_roi = ImageTk.PhotoImage(Image.fromarray(small))
            self.preview.delete("all")
            ox, oy = (pw - small.shape[1]) // 2, (ph - small.shape[0]) // 2
            self.preview.create_image(ox, oy, anchor="nw", image=self.tk_roi)
            for a, b in spans:
                self.preview.create_rectangle(ox + a * s, oy,
                                              ox + (b + 1) * s,
                                              oy + small.shape[0],
                                              outline=ACCENT, width=2)

        # ---------- resistor drawing ----------
        def draw_resistor(self, cols):
            c = self.pic
            c.delete("all")
            n = self.nbands.get()
            c.create_line(8, 45, 70, 45, fill="#9aa4b5", width=6, capstyle="round")
            c.create_line(290, 45, 352, 45, fill="#9aa4b5", width=6,
                          capstyle="round")
            x1, y1, x2, y2, r = 70, 15, 290, 75, 24
            pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r,
                   x2, y2, x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r,
                   x1, y1 + r, x1, y1]
            c.create_polygon(pts, smooth=True, fill="#d9b98a", outline="#b8976a",
                             width=2)
            xs = {3: [110, 150, 190], 4: [100, 135, 170, 245],
                  5: [92, 124, 156, 188, 250]}[n]
            for x, col in zip(xs, cols):
                fill = SWATCH.get(col)
                if fill:
                    c.create_rectangle(x, y1 + 1, x + 14, y2 - 1, fill=fill,
                                       outline="")
                else:
                    c.create_rectangle(x, y1 + 6, x + 14, y2 - 6, outline="#9c8460",
                                       dash=(2, 3))
            # soft highlight for a 3D feel
            c.create_line(x1 + 22, y1 + 8, x2 - 22, y1 + 8, fill="#ecd3ab",
                          width=3, capstyle="round")

        # ---------- slots / result ----------
        def refresh_slots(self):
            n = self.nbands.get()
            for i, box in enumerate(self.slot_boxes):
                box.configure(state="readonly" if i < n else "disabled")
                if i >= n:
                    self.slot_vars[i].set("")
            self.update_result()

        def update_result(self):
            n = self.nbands.get()
            cols = [v.get() for v in self.slot_vars[:n]]
            for i, v in enumerate(self.slot_vars):
                sw, dot = self.slot_sw[i]
                sw.itemconfig(dot, fill=SWATCH.get(v.get(), CARD2))
            self.draw_resistor(cols)

            if any(c == "" for c in cols):
                self.value_var.set("—")
                self.tol_var.set("—")
                self.range_var.set("Fill every band colour to see the value.")
                self.value_lbl.configure(fg=ACCENT)
                return
            try:
                _, ohms, tol = calculate(cols)
                self.value_var.set(format_ohms(ohms))
                self.tol_var.set(f"±{tol:g}%")
                lo, hi = ohms * (1 - tol / 100), ohms * (1 + tol / 100)
                self.range_var.set(f"Range:  {format_ohms(lo)}  –  "
                                   f"{format_ohms(hi)}")
                self.value_lbl.configure(fg=ACCENT)
            except ValueError as err:
                self.value_var.set("Invalid")
                self.tol_var.set("—")
                self.range_var.set(str(err))
                self.value_lbl.configure(fg=BAD)

    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    run_gui(sys.argv[1] if len(sys.argv) > 1 else None)
