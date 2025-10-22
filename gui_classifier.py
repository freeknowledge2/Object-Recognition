"""
AI Image Classifier - GUI Application
Graphical interface for image classification using trained STL-10 model
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn as nn
from torchvision import transforms, models
import os
import threading

# ============ DEFINICJA MODELU ============
class SmartModel(nn.Module):
    def __init__(self):
        super(SmartModel, self).__init__()
        self.backbone = models.resnet50(pretrained=False)
        num_ftrs = self.backbone.fc.in_features
        # type: ignore - Pylance doesn't recognize dynamic attribute replacement
        self.backbone.fc = nn.Sequential(  # type: ignore
            nn.Dropout(0.4),
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )
    
    def forward(self, x):
        return self.backbone(x)

# ============ CLASSES AND EMOJI ============
CLASSES = ['Airplane', 'Bird', 'Car', 'Cat', 'Deer', 
           'Dog', 'Horse', 'Monkey', 'Ship', 'Truck']

CLASS_EMOJI = ['✈️', '🐦', '🚗', '🐱', '🦌', 
               '🐕', '🐴', '🐵', '🚢', '🚚']

# ============ MAIN GUI ============
class ImageClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Classifier - STL-10")
        self.root.geometry("900x700")
        self.root.configure(bg='#2b2b2b')
        
        # Styling
        self.setup_styles()
        
        # Model
        self.device = None
        self.model = None
        self.transform = None
        self.current_image = None
        self.current_image_path = None
        
        # UI
        self.create_widgets()
        
        # Load model in background
        self.load_model_thread()
    
    def setup_styles(self):
        """Configure styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main button
        style.configure('Big.TButton', 
                       font=('Arial', 14, 'bold'),
                       padding=15,
                       background='#4CAF50',
                       foreground='white')
        
        # Clear button
        style.configure('Clear.TButton',
                       font=('Arial', 11),
                       padding=10,
                       background='#f44336',
                       foreground='white')
    
    def create_widgets(self):
        """Create interface"""
        
        # ===== HEADER =====
        header = tk.Frame(self.root, bg='#1e1e1e', height=80)
        header.pack(fill='x', pady=(0, 10))
        
        title = tk.Label(header, 
                        text="🤖 AI Image Classifier", 
                        font=('Arial', 24, 'bold'),
                        bg='#1e1e1e',
                        fg='#4CAF50')
        title.pack(pady=15)
        
        subtitle = tk.Label(header,
                           text="STL-10 Model • Accuracy: 91.96%",
                           font=('Arial', 11),
                           bg='#1e1e1e',
                           fg='#888888')
        subtitle.pack()
        
        # ===== MAIN CONTAINER =====
        main_container = tk.Frame(self.root, bg='#2b2b2b')
        main_container.pack(fill='both', expand=True, padx=20, pady=10)
        
        # LEFT SIDE - Image
        left_frame = tk.Frame(main_container, bg='#1e1e1e', relief='groove', bd=2)
        left_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        
        img_label = tk.Label(left_frame,
                            text="Select Image",
                            font=('Arial', 13),
                            bg='#1e1e1e',
                            fg='#888888')
        img_label.pack(pady=10)
        
        # Image panel
        self.image_panel = tk.Label(left_frame, 
                                   bg='#1e1e1e',
                                   text="📷\n\nClick button\nto select image",
                                   font=('Arial', 16),
                                   fg='#555555')
        self.image_panel.pack(pady=20, padx=20, expand=True)
        
        # Buttons
        button_frame = tk.Frame(left_frame, bg='#1e1e1e')
        button_frame.pack(pady=15)
        
        self.select_btn = ttk.Button(button_frame,
                                     text="📁 Select Image",
                                     command=self.select_image,
                                     style='Big.TButton')
        self.select_btn.pack(side='left', padx=5)
        
        self.clear_btn = ttk.Button(button_frame,
                                    text="🗑️ Clear",
                                    command=self.clear_image,
                                    style='Clear.TButton',
                                    state='disabled')
        self.clear_btn.pack(side='left', padx=5)
        
        # RIGHT SIDE - Results
        right_frame = tk.Frame(main_container, bg='#1e1e1e', relief='groove', bd=2)
        right_frame.pack(side='right', fill='both', expand=True)
        
        result_label = tk.Label(right_frame,
                               text="📊 Prediction Results",
                               font=('Arial', 13, 'bold'),
                               bg='#1e1e1e',
                               fg='#4CAF50')
        result_label.pack(pady=15)
        
        # Model status
        self.status_label = tk.Label(right_frame,
                                    text="⏳ Loading model...",
                                    font=('Arial', 10),
                                    bg='#1e1e1e',
                                    fg='#FFA500')
        self.status_label.pack(pady=5)
        
        # Separator
        sep = ttk.Separator(right_frame, orient='horizontal')
        sep.pack(fill='x', padx=20, pady=10)
        
        # Results panel
        self.results_frame = tk.Frame(right_frame, bg='#1e1e1e')
        self.results_frame.pack(fill='both', expand=True, padx=20, pady=10)
        
        self.result_labels = []
        for i in range(3):
            frame = tk.Frame(self.results_frame, bg='#2b2b2b', relief='raised', bd=1)
            frame.pack(fill='x', pady=8)
            
            label = tk.Label(frame,
                           text=f"",
                           font=('Arial', 14),
                           bg='#2b2b2b',
                           fg='#ffffff',
                           anchor='w',
                           padx=15,
                           pady=10)
            label.pack(fill='x')
            self.result_labels.append(label)
        
        # Progress bar
        self.progress = ttk.Progressbar(right_frame, 
                                       mode='indeterminate',
                                       length=300)
        
        # Info at bottom
        info_frame = tk.Frame(self.root, bg='#1e1e1e')
        info_frame.pack(fill='x', pady=(10, 0))
        
        info = tk.Label(info_frame,
                       text="💡 Supported formats: PNG, JPG, JPEG, BMP, GIF",
                       font=('Arial', 9),
                       bg='#1e1e1e',
                       fg='#666666')
        info.pack(pady=5)
    
    def load_model_thread(self):
        """Load model in separate thread"""
        thread = threading.Thread(target=self.load_model, daemon=True)
        thread.start()
    
    def load_model(self):
        """Loading model"""
        try:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            # Check if file exists
            if not os.path.exists('best_model_STL10.pt'):
                self.root.after(0, lambda: messagebox.showerror(
                    "Error",
                    "File best_model_STL10.pt not found!\n\n"
                    "Make sure the model file is in the same folder."))
                self.root.after(0, lambda: self.status_label.config(
                    text="❌ Error: Model not found", fg='#f44336'))
                return
            
            # Load model
            self.model = SmartModel().to(self.device)
            checkpoint = torch.load('best_model_STL10.pt', map_location=self.device)
            self.model.load_state_dict(checkpoint['model'])
            self.model.eval()
            
            # Transforms
            self.transform = transforms.Compose([
                transforms.Resize((96, 96)),
                transforms.ToTensor(),
                transforms.Normalize((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713))
            ])
            
            # Update UI
            self.root.after(0, lambda: self.status_label.config(
                text=f"✅ Model loaded ({self.device})", 
                fg='#4CAF50'))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror(
                "Model loading error",
                f"Failed to load model:\n\n{str(e)}"))
            self.root.after(0, lambda: self.status_label.config(
                text="❌ Loading error", fg='#f44336'))
    
    def select_image(self):
        """Select image"""
        if self.model is None:
            messagebox.showwarning("Wait", "Model is still loading...")
            return
        
        file_path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.bmp *.gif"),
                ("PNG", "*.png"),
                ("JPEG", "*.jpg *.jpeg"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self.display_image(file_path)
            self.classify_image(file_path)
            self.clear_btn.config(state='normal')
    
    def display_image(self, path):
        """Display image"""
        try:
            img = Image.open(path)
            img.thumbnail((400, 400), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            self.image_panel.config(image=photo, text="")
            self.image_panel.image = photo  # type: ignore - Keep reference to prevent garbage collection
            self.current_image = img
        except Exception as e:
            messagebox.showerror("Error", f"Cannot load image:\n{str(e)}")
    
    def classify_image(self, path):
        """Classification in separate thread"""
        self.progress.pack(pady=10)
        self.progress.start()
        
        thread = threading.Thread(target=self._classify_worker, args=(path,), daemon=True)
        thread.start()
    
    def _classify_worker(self, path):
        """Worker for classification"""
        try:
            img = Image.open(path).convert('RGB')
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)  # type: ignore
            
            with torch.no_grad():
                output = self.model(img_tensor)  # type: ignore
                probabilities = torch.nn.functional.softmax(output, dim=1)
                top3_prob, top3_idx = torch.topk(probabilities, 3)
            
            results = []
            for i, (prob, idx) in enumerate(zip(top3_prob[0], top3_idx[0])):
                idx_int = int(idx.item())  # Convert to int to avoid type errors
                class_name = CLASSES[idx_int]
                emoji = CLASS_EMOJI[idx_int]
                confidence = prob.item() * 100
                results.append((emoji, class_name, confidence))
            
            self.root.after(0, lambda: self.display_results(results))
            
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror(
                "Classification error",
                f"Failed to classify image:\n{str(e)}"))
        finally:
            self.root.after(0, lambda: self.progress.stop())
            self.root.after(0, lambda: self.progress.pack_forget())
    
    def display_results(self, results):
        """Display results"""
        medals = ['🥇', '🥈', '🥉']
        colors = ['#FFD700', '#C0C0C0', '#CD7F32']
        
        for i, (label, (emoji, class_name, confidence)) in enumerate(zip(self.result_labels, results)):
            text = f"{medals[i]} {emoji} {class_name}  •  {confidence:.1f}%"
            label.config(text=text, fg=colors[i])
    
    def clear_image(self):
        """Clear image and results"""
        self.image_panel.config(image='', 
                               text="📷\n\nClick button\nto select image",
                               fg='#555555')
        self.current_image = None
        self.current_image_path = None
        
        for label in self.result_labels:
            label.config(text="")
        
        self.clear_btn.config(state='disabled')

# ============ LAUNCH ============
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageClassifierGUI(root)
    root.mainloop()
