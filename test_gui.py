"""
Test uruchomienia GUI z debugowaniem
"""
import sys
print("Python:", sys.version)
print("Path:", sys.executable)

try:
    import tkinter as tk
    print("✓ tkinter załadowany")
except Exception as e:
    print("✗ Błąd tkinter:", e)
    sys.exit(1)

try:
    from PIL import Image, ImageTk
    print("✓ PIL załadowany")
except Exception as e:
    print("✗ Błąd PIL:", e)
    sys.exit(1)

try:
    import torch
    print("✓ PyTorch załadowany")
    print("  CUDA available:", torch.cuda.is_available())
except Exception as e:
    print("✗ Błąd PyTorch:", e)
    sys.exit(1)

print("\n" + "="*50)
print("Wszystkie moduły OK! Uruchamiam GUI...")
print("="*50 + "\n")

# Uruchom GUI
try:
    from gui_classifier import ImageClassifierGUI
    root = tk.Tk()
    app = ImageClassifierGUI(root)
    print("✓ GUI utworzony, uruchamiam mainloop...")
    root.mainloop()
except Exception as e:
    print(f"\n✗ BŁĄD podczas tworzenia GUI:")
    print(f"  {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
