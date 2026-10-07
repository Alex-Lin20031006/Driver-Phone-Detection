"""Run inference in a worker; keep all Tk operations on the UI thread."""
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
from .detection import detect


def launch(device="cpu"):
    import tkinter as tk
    from tkinter import filedialog, messagebox
    root = tk.Tk()
    root.title("Driver Phone Detection")
    root.geometry("620x290")
    weights, source = tk.StringVar(), tk.StringVar()
    status = tk.StringVar(value="Select your trained best.pt and a recorded video.")
    queue = Queue()
    busy = False

    def choose(variable, types):
        value = filedialog.askopenfilename(filetypes=types)
        if value:
            variable.set(value)

    for caption, variable, types in (
        ("Trained weights", weights, [("PyTorch model", "*.pt")]),
        ("Video", source, [("Video", "*.mp4 *.avi *.mov")]),
    ):
        tk.Button(root, text=caption, command=lambda v=variable, t=types: choose(v, t)).pack(pady=4)
        tk.Entry(root, textvariable=variable, width=75).pack()

    def start():
        nonlocal busy
        if not weights.get() or not source.get():
            messagebox.showerror("Missing input", "Select both weights and video.")
            return
        busy = True
        button.config(state="disabled")
        status.set("Processing video; results will be saved when finished.")
        w, s = weights.get(), source.get()
        out = Path("outputs") / datetime.now().strftime("gui-%Y%m%d-%H%M%S-%f")
        def work():
            try:
                queue.put((True, detect(w, s, out, device=device)))
            except Exception as exc:
                queue.put((False, str(exc)))
        Thread(target=work, daemon=True).start()

    def poll():
        nonlocal busy
        try:
            ok, value = queue.get_nowait()
            busy = False
            button.config(state="normal")
            status.set("Finished." if ok else "Processing failed.")
            if ok:
                messagebox.showinfo("Complete", f"Video: {value['video']}\nCSV: {value['csv']}")
            else:
                messagebox.showerror("Error", value)
        except Empty:
            pass
        root.after(150, poll)

    def close():
        if busy:
            messagebox.showinfo("Processing", "Please wait for processing to finish before closing.")
        else:
            root.destroy()

    button = tk.Button(root, text="Start detection", command=start)
    button.pack(pady=12)
    tk.Label(root, textvariable=status, wraplength=580).pack()
    root.protocol("WM_DELETE_WINDOW", close)
    poll()
    root.mainloop()
