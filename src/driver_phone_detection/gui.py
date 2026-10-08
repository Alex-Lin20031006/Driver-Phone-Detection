"""Responsive Tkinter UI: workers send messages; only the UI thread uses Tk."""
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from threading import Event, Thread
from .detection import detect


def launch(device='cpu'):
    """Select a checkpoint/video, monitor progress, and safely stop processing."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    root = tk.Tk()
    root.title('Driver Phone Detection')
    root.geometry('700x440')
    weights, source, confidence, event_class = (tk.StringVar(value=v) for v in ('', '', '0.7', ''))
    status = tk.StringVar(value='Select trained weights and a recorded video.')
    messages, stop = Queue(), Event()
    busy, closing = False, False

    def choose(variable, types):
        """Select input paths; the shared inference function validates them."""
        value = filedialog.askopenfilename(filetypes=types)
        if value:
            variable.set(value)

    for caption, variable, types in (
        ('Trained weights', weights, [('PyTorch model', '*.pt')]),
        ('Recorded video', source, [('Video', '*.mp4 *.avi *.mov')]),
    ):
        tk.Button(root, text=caption, command=lambda v=variable, t=types: choose(v, t)).pack(pady=4)
        tk.Entry(root, textvariable=variable, width=85).pack()
    for caption, variable in (('Confidence (0–1)', confidence),
                              ('Optional event class, e.g. phone (blank disables events)', event_class)):
        tk.Label(root, text=caption).pack(pady=(8, 0))
        tk.Entry(root, textvariable=variable, width=28).pack()
    bar = ttk.Progressbar(root, maximum=100, length=580)
    bar.pack(pady=10)

    def start():
        """Snapshot Tk variables before spawning the worker; no Tk calls there."""
        nonlocal busy
        if not weights.get() or not source.get():
            messagebox.showerror('Missing input', 'Select both weights and video.')
            return
        try:
            threshold = float(confidence.get())
            if not 0 <= threshold <= 1:
                raise ValueError
        except ValueError:
            messagebox.showerror('Invalid confidence', 'Enter a number between zero and one.')
            return
        w, s, event = weights.get(), source.get(), event_class.get().strip() or None
        out = Path('outputs') / datetime.now().strftime('gui-%Y%m%d-%H%M%S-%f')
        busy = True
        stop.clear()
        start_button.config(state='disabled')
        stop_button.config(state='normal')
        bar['value'] = 0
        status.set('Loading model and processing…')

        def work():
            """Use queue messages to preserve Tk thread safety."""
            try:
                result = detect(w, s, out, conf=threshold, device=device, event_class=event,
                    stop_event=stop, progress=lambda done, total: messages.put(('progress', (done, total))))
                messages.put(('complete', result))
            except Exception as exc:
                messages.put(('error', str(exc)))
        Thread(target=work, daemon=True).start()

    def cancel():
        """Request cancellation between frames; never kill a native GPU call."""
        stop.set()
        stop_button.config(state='disabled')
        status.set('Stopping after the current operation…')

    def poll():
        """Drain messages without blocking UI interaction."""
        nonlocal busy
        try:
            while True:
                kind, value = messages.get_nowait()
                if kind == 'progress':
                    done, total = value
                    if total:
                        bar['value'] = min(100, 100 * done / total)
                    status.set(f'Processed {done} frames' + (f' / {total}' if total else ''))
                else:
                    busy = False
                    start_button.config(state='normal')
                    stop_button.config(state='disabled')
                    if closing:
                        root.destroy()
                        return
                    if kind == 'complete':
                        status.set(f"Finished: {value['frames']} frames ({value['status']}).")
                        messagebox.showinfo('Results saved', f"CSV: {value['csv']}\nVideo: {value['video']}\nEvents: {value['event_count']}")
                    else:
                        status.set('Failed; partial artifacts may remain.')
                        messagebox.showerror('Error', value)
        except Empty:
            pass
        root.after(150, poll)

    def close():
        """Wait for file/decoder cleanup instead of terminating mid-write."""
        nonlocal closing
        if busy:
            closing = True
            cancel()
        else:
            root.destroy()

    start_button = tk.Button(root, text='Start detection', command=start)
    start_button.pack()
    stop_button = tk.Button(root, text='Stop', command=cancel, state='disabled')
    stop_button.pack(pady=5)
    tk.Label(root, textvariable=status, wraplength=650).pack()
    root.protocol('WM_DELETE_WINDOW', close)
    poll()
    root.mainloop()
