from PIL import Image, ImageTk

from .camera import Array


def show(image: Array) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("miniRT")
    photo = ImageTk.PhotoImage(Image.fromarray(image))
    tk.Label(root, image=photo).pack()
    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()
