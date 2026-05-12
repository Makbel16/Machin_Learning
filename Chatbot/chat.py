# chat.py
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import json
import random
import re
from datetime import datetime
import threading
import numpy as np
import os
import traceback
import ssl

# Fix NLTK setup first
def setup_nltk():
    """Setup NLTK with proper error handling"""
    try:
        # Fix SSL for downloads
        try:
            _create_unverified_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        else:
            ssl._create_default_https_context = _create_unverified_https_context
        
        import nltk
        
        # Set NLTK data path
        nltk_data_dir = os.path.expanduser('~/nltk_data')
        os.makedirs(nltk_data_dir, exist_ok=True)
        
        if nltk_data_dir not in nltk.data.path:
            nltk.data.path.append(nltk_data_dir)
        
        # Download required data with error handling
        required_packages = ['punkt', 'punkt_tab', 'wordnet', 'stopwords']
        
        for package in required_packages:
            try:
                print(f"📥 Checking {package}...")
                nltk.download(package, quiet=True, download_dir=nltk_data_dir)
            except Exception as e:
                print(f"⚠️ Could not download {package}: {e}")
        
        # Test tokenizer
        try:
            from nltk.tokenize import word_tokenize
            word_tokenize("test")
            print("✅ NLTK tokenizer working!")
        except LookupError as e:
            print(f"⚠️ Tokenizer not ready: {e}")
            # Try alternate method for punkt_tab
            try:
                nltk.download('punkt', quiet=False)
                nltk.download('punkt_tab', quiet=False)
            except:
                pass
        
        return True
        
    except ImportError:
        print("⚠️ NLTK not installed. Install with: pip install nltk")
        return False
    except Exception as e:
        print(f"⚠️ NLTK setup error: {e}")
        return False

# Run NLTK setup
NLTK_READY = setup_nltk()

# Now import NLTK modules safely
if NLTK_READY:
    try:
        import nltk
        from nltk.corpus import wordnet, stopwords
        from nltk.tokenize import word_tokenize
        from nltk.tokenize import RegexpTokenizer
        
        # Use regex tokenizer as fallback
        TOKENIZER = RegexpTokenizer(r'\w+')
        NLTK_AVAILABLE = True
    except:
        NLTK_AVAILABLE = False
        TOKENIZER = None
else:
    NLTK_AVAILABLE = False
    TOKENIZER = None

# Try to import sklearn
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ scikit-learn not installed. Install with: pip install scikit-learn")

class IntelligentChatBot:
    def __init__(self, knowledge_file='knowledge.json'):
        self.knowledge_file = knowledge_file
        self.knowledge_base = {}
        self.questions = []
        
        # Initialize vectorizer
        if SKLEARN_AVAILABLE:
            self.vectorizer = TfidfVectorizer()
            self.question_vectors = None
        else:
            self.vectorizer = None
            self.question_vectors = None
        
        # Fallback responses
        self.fallback_responses = [
            "That's interesting! Tell me more.",
            "I'm still learning about that. What do you think?",
            "Great question! What's your perspective?",
            "I'd love to learn more from you about this.",
            "That's a fascinating topic!",
            "Can you share more about that?",
            "I'm curious to hear your thoughts on this."
        ]
        
        # Initialize knowledge
        self.initialize_knowledge()
        self.load_knowledge()
        
    def initialize_knowledge(self):
        """Initialize with basic knowledge"""
        initial_knowledge = {
            "hello": "Hello! How can I help you today?",
            "hi": "Hi there! What's on your mind?",
            "how are you": "I'm doing great, thanks for asking!",
            "what is your name": "I'm your AI Learning Assistant!",
            "who created you": "I was created using Python and machine learning!",
            "what can you do": "I can answer questions, learn from conversations, and help with various topics!",
            "help": "Just type your question or click 'Teach Bot' to teach me something new!",
            "bye": "Goodbye! Come back anytime! 👋",
            "thanks": "You're welcome! 😊",
            "thank you": "My pleasure!",
            "what is python": "Python is a popular programming language known for its simplicity!",
            "who are you": "I'm your AI chat assistant that learns from conversations!"
        }
        
        # Merge with existing knowledge
        if os.path.exists(self.knowledge_file):
            try:
                with open(self.knowledge_file, 'r') as f:
                    existing = json.load(f)
                    initial_knowledge.update(existing)
            except:
                pass
            
        self.knowledge_base = initial_knowledge
        self.save_knowledge()
        
    def load_knowledge(self):
        """Load knowledge from file"""
        if os.path.exists(self.knowledge_file):
            try:
                with open(self.knowledge_file, 'r') as f:
                    self.knowledge_base = json.load(f)
            except:
                print(f"⚠️ Could not load {self.knowledge_file}")
            
        self.questions = list(self.knowledge_base.keys())
        self.update_vectors()
        
    def save_knowledge(self):
        """Save knowledge to file"""
        try:
            with open(self.knowledge_file, 'w') as f:
                json.dump(self.knowledge_base, f, indent=4)
        except:
            print("⚠️ Could not save knowledge file")
            
    def update_vectors(self):
        """Update TF-IDF vectors"""
        if SKLEARN_AVAILABLE and self.vectorizer and self.questions:
            try:
                self.question_vectors = self.vectorizer.fit_transform(self.questions)
            except:
                self.question_vectors = None
                
    def preprocess_text(self, text):
        """Clean and preprocess text"""
        if not text:
            return ""
        # Convert to lowercase
        text = text.lower()
        # Remove special characters but keep letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Remove extra spaces
        text = ' '.join(text.split())
        return text
    
    def tokenize_text(self, text):
        """Safely tokenize text"""
        if not text:
            return []
        
        # Use regex tokenizer if NLTK is not available
        if not NLTK_AVAILABLE or not TOKENIZER:
            return text.split()
        
        try:
            # Try NLTK tokenizer
            return word_tokenize(text)
        except:
            try:
                # Try regex tokenizer
                return TOKENIZER.tokenize(text)
            except:
                # Fallback to simple split
                return text.split()
    
    def simple_match(self, user_input):
        """Simple keyword matching"""
        user_input_lower = user_input.lower()
        
        # Check for exact matches
        for question, answer in self.knowledge_base.items():
            if question.lower() in user_input_lower:
                return answer
        
        # Check for keyword matches
        words = set(user_input_lower.split())
        best_match = None
        best_count = 0
        
        for question, answer in self.knowledge_base.items():
            question_words = set(question.lower().split())
            match_count = len(words.intersection(question_words))
            if match_count > best_count:
                best_count = match_count
                best_match = answer
        
        if best_count > 1:  # At least 2 words match
            return best_match
        return None
    
    def generate_response(self, user_input):
        """Generate response for any query"""
        try:
            if not user_input or not user_input.strip():
                return "Please type something!"
            
            # Try ML matching
            if SKLEARN_AVAILABLE and self.question_vectors is not None:
                response = self.ml_match(user_input)
                if response:
                    return response
            
            # Try simple matching
            response = self.simple_match(user_input)
            if response:
                return response
            
            # Generate intelligent response
            return self.generate_intelligent_response(user_input)
            
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
            return self.generate_intelligent_response(user_input)
    
    def ml_match(self, user_input):
        """Match using machine learning"""
        try:
            if not self.questions:
                return None
                
            processed_input = self.preprocess_text(user_input)
            user_vector = self.vectorizer.transform([processed_input])
            similarities = cosine_similarity(user_vector, self.question_vectors).flatten()
            
            best_match_idx = np.argmax(similarities)
            best_score = similarities[best_match_idx]
            
            if best_score > 0.2:
                return self.knowledge_base[self.questions[best_match_idx]]
                
        except Exception as e:
            print(f"ML match error: {e}")
            
        return None
    
    def generate_intelligent_response(self, user_input):
        """Generate intelligent response when no match"""
        try:
            processed_input = self.preprocess_text(user_input)
            words = processed_input.split()
            keywords = [w for w in words if len(w) > 3]
            
            # Check for questions
            if any(w in processed_input for w in ['what', 'who', 'where', 'when', 'why', 'how']):
                if keywords:
                    return f"That's a great question about {keywords[0]}. What do you think?"
                else:
                    return "That's an interesting question! What's your take on this?"
            else:
                if keywords:
                    topic = keywords[0]
                    responses = [
                        f"Tell me more about {topic}.",
                        f"I'd love to learn about {topic} from you.",
                        f"What interests you about {topic}?",
                        f"That's fascinating! What else can you share about {topic}?"
                    ]
                    return random.choice(responses)
                else:
                    return random.choice(self.fallback_responses)
                    
        except Exception as e:
            print(f"Intelligent response error: {e}")
            return random.choice(self.fallback_responses)
    
    def learn_from_conversation(self, question, answer):
        """Learn new question-answer pair"""
        try:
            processed_question = self.preprocess_text(question)
            
            if not processed_question or not answer:
                return False
                
            self.knowledge_base[processed_question] = answer
            self.questions = list(self.knowledge_base.keys())
            self.update_vectors()
            self.save_knowledge()
            return True
            
        except Exception as e:
            print(f"Learning error: {e}")
            return False

class ModernChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 AI Learning Assistant")
        self.root.geometry("900x600")
        
        # Colors
        self.colors = {
            'bg': '#2b2b2b',
            'fg': '#ffffff',
            'accent': '#00a8ff',
            'user_bubble': '#00a8ff',
            'bot_bubble': '#404040',
            'input_bg': '#363636'
        }
        
        self.root.configure(bg=self.colors['bg'])
        
        # Initialize chatbot
        print("🤖 Initializing chatbot...")
        self.bot = IntelligentChatBot()
        print(f"✅ Chatbot ready! I know {len(self.bot.knowledge_base)} topics.")
        
        # Setup UI
        self.setup_ui()
        
        # Bind events
        self.root.bind('<Return>', self.send_message_event)
        
    def setup_ui(self):
        """Create the UI"""
        
        # Main container
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header
        header = tk.Frame(main_frame, bg=self.colors['bg'])
        header.pack(fill=tk.X, pady=(0, 10))
        
        title = tk.Label(header, text="🤖 AI Learning Assistant", 
                        bg=self.colors['bg'], fg=self.colors['fg'],
                        font=('Arial', 16, 'bold'))
        title.pack(side=tk.LEFT)
        
        # Knowledge count
        self.knowledge_label = tk.Label(header, 
                                       text=f"📚 {len(self.bot.knowledge_base)} topics",
                                       bg=self.colors['bg'], fg=self.colors['accent'],
                                       font=('Arial', 11))
        self.knowledge_label.pack(side=tk.RIGHT)
        
        # Chat display area
        self.chat_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        self.chat_frame.pack(fill=tk.BOTH, expand=True)
        
        # Create canvas for scrolling
        self.canvas = tk.Canvas(self.chat_frame, bg=self.colors['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.chat_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg=self.colors['bg'])
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Input area
        input_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        input_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Text input
        self.input_text = scrolledtext.ScrolledText(
            input_frame,
            height=3,
            wrap=tk.WORD,
            bg=self.colors['input_bg'],
            fg=self.colors['fg'],
            font=('Arial', 11),
            insertbackground=self.colors['accent']
        )
        self.input_text.pack(fill=tk.X, pady=(0, 10))
        
        # Buttons frame
        button_frame = tk.Frame(input_frame, bg=self.colors['bg'])
        button_frame.pack(fill=tk.X)
        
        # Send button
        self.send_btn = tk.Button(button_frame, text="📤 Send", 
                                  command=self.send_message,
                                  bg=self.colors['accent'], fg='white',
                                  font=('Arial', 11, 'bold'),
                                  relief=tk.FLAT, padx=20, pady=5)
        self.send_btn.pack(side=tk.RIGHT, padx=5)
        
        # Teach button
        self.teach_btn = tk.Button(button_frame, text="📚 Teach Bot",
                                   command=self.open_teaching_dialog,
                                   bg=self.colors['bot_bubble'], fg='white',
                                   font=('Arial', 11), relief=tk.FLAT,
                                   padx=20, pady=5)
        self.teach_btn.pack(side=tk.RIGHT, padx=5)
        
        # Clear button
        self.clear_btn = tk.Button(button_frame, text="🗑️ Clear",
                                   command=self.clear_chat,
                                   bg=self.colors['bot_bubble'], fg='white',
                                   font=('Arial', 11), relief=tk.FLAT,
                                   padx=20, pady=5)
        self.clear_btn.pack(side=tk.LEFT)
        
        # Show welcome message
        self.show_welcome_message()
        
    def show_welcome_message(self):
        """Show welcome message"""
        nltk_status = "✅" if NLTK_READY else "⚠️"
        sklearn_status = "✅" if SKLEARN_AVAILABLE else "⚠️"
        
        welcome = f"""✨ **Welcome to AI Learning Assistant!** ✨

📊 **System Status:**
• NLTK: {nltk_status}
• scikit-learn: {sklearn_status}
• Knowledge: {len(self.bot.knowledge_base)} topics

💡 **What you can do:**
• Ask me anything
• Click "Teach Bot" to add knowledge
• Type your message and press Enter

Let's chat! 🚀"""
        self.add_message(welcome, 'bot')
    
    def add_message(self, message, sender):
        """Add message to chat"""
        # Message frame
        msg_frame = tk.Frame(self.scrollable_frame, bg=self.colors['bg'])
        msg_frame.pack(fill=tk.X, pady=5, padx=10)
        
        # Sender and time
        info_frame = tk.Frame(msg_frame, bg=self.colors['bg'])
        info_frame.pack(fill=tk.X)
        
        if sender == 'user':
            sender_text = "👤 You"
            bubble_color = self.colors['user_bubble']
            align = tk.RIGHT
            info_frame.pack(side=tk.RIGHT)
        else:
            sender_text = "🤖 Assistant"
            bubble_color = self.colors['bot_bubble']
            align = tk.LEFT
            info_frame.pack(side=tk.LEFT)
        
        # Sender label
        tk.Label(info_frame, text=sender_text,
                bg=self.colors['bg'], fg='#888888',
                font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=5)
        
        # Time
        current_time = datetime.now().strftime("%H:%M")
        tk.Label(info_frame, text=current_time,
                bg=self.colors['bg'], fg='#666666',
                font=('Arial', 8)).pack(side=tk.LEFT)
        
        # Message bubble
        bubble_frame = tk.Frame(msg_frame, bg=self.colors['bg'])
        bubble_frame.pack(fill=tk.X, pady=(2, 0))
        
        if sender == 'user':
            bubble_frame.pack(side=tk.RIGHT)
        
        # Message text
        msg_label = tk.Label(bubble_frame, text=message,
                            bg=bubble_color, fg='white',
                            font=('Arial', 11), wraplength=500,
                            justify=align, padx=15, pady=10)
        msg_label.pack()
        
        # Scroll to bottom
        self.root.after(100, self.scroll_to_bottom)
    
    def scroll_to_bottom(self):
        """Scroll to bottom of chat"""
        self.canvas.yview_moveto(1.0)
    
    def send_message_event(self, event):
        """Handle Enter key"""
        if not event.state & 0x1:  # Shift not pressed
            self.send_message()
            return 'break'
    
    def send_message(self):
        """Send message"""
        message = self.input_text.get('1.0', 'end-1c').strip()
        
        if not message:
            return
        
        # Clear input
        self.input_text.delete('1.0', 'end')
        
        # Add user message
        self.add_message(message, 'user')
        
        # Update GUI
        self.root.update()
        
        # Get bot response
        try:
            response = self.bot.generate_response(message)
            self.add_message(response, 'bot')
            
            # Update knowledge count
            self.knowledge_label.config(text=f"📚 {len(self.bot.knowledge_base)} topics")
            
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            self.add_message(error_msg, 'bot')
            print(f"Error: {e}")
            traceback.print_exc()
    
    def open_teaching_dialog(self):
        """Open dialog to teach bot"""
        dialog = tk.Toplevel(self.root)
        dialog.title("📚 Teach Bot")
        dialog.geometry("500x400")
        dialog.configure(bg=self.colors['bg'])
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Center dialog
        dialog.update_idletasks()
        x = (dialog.winfo_screenwidth() // 2) - (dialog.winfo_width() // 2)
        y = (dialog.winfo_screenheight() // 2) - (dialog.winfo_height() // 2)
        dialog.geometry(f'+{x}+{y}')
        
        # Title
        tk.Label(dialog, text="📚 Teach Me Something New!",
                bg=self.colors['bg'], fg=self.colors['fg'],
                font=('Arial', 14, 'bold')).pack(pady=20)
        
        # Question
        tk.Label(dialog, text="Question:",
                bg=self.colors['bg'], fg=self.colors['fg'],
                font=('Arial', 11)).pack(anchor=tk.W, padx=20)
        
        q_text = scrolledtext.ScrolledText(dialog, height=3,
                                          bg=self.colors['input_bg'],
                                          fg=self.colors['fg'],
                                          font=('Arial', 11))
        q_text.pack(fill=tk.X, padx=20, pady=10)
        
        # Answer
        tk.Label(dialog, text="Answer:",
                bg=self.colors['bg'], fg=self.colors['fg'],
                font=('Arial', 11)).pack(anchor=tk.W, padx=20)
        
        a_text = scrolledtext.ScrolledText(dialog, height=3,
                                          bg=self.colors['input_bg'],
                                          fg=self.colors['fg'],
                                          font=('Arial', 11))
        a_text.pack(fill=tk.X, padx=20, pady=10)
        
        def submit():
            question = q_text.get('1.0', 'end-1c').strip()
            answer = a_text.get('1.0', 'end-1c').strip()
            
            if question and answer:
                if self.bot.learn_from_conversation(question, answer):
                    self.add_message(f"📚 **I learned:**\n\nQ: {question}\nA: {answer}", 'bot')
                    self.knowledge_label.config(text=f"📚 {len(self.bot.knowledge_base)} topics")
                    dialog.destroy()
                    messagebox.showinfo("Success", "Thanks for teaching me! 🌟")
                else:
                    messagebox.showerror("Error", "Failed to learn. Please try again.")
            else:
                messagebox.showwarning("Incomplete", "Please fill both fields.")
        
        # Buttons
        btn_frame = tk.Frame(dialog, bg=self.colors['bg'])
        btn_frame.pack(fill=tk.X, padx=20, pady=20)
        
        tk.Button(btn_frame, text="✅ Submit", command=submit,
                 bg='#4cd964', fg='white', font=('Arial', 11),
                 relief=tk.FLAT, padx=20, pady=5).pack(side=tk.RIGHT, padx=5)
        
        tk.Button(btn_frame, text="❌ Cancel", command=dialog.destroy,
                 bg='#ff3b30', fg='white', font=('Arial', 11),
                 relief=tk.FLAT, padx=20, pady=5).pack(side=tk.RIGHT)
    
    def clear_chat(self):
        """Clear chat history"""
        if messagebox.askyesno("Clear Chat", "Clear all messages?"):
            for widget in self.scrollable_frame.winfo_children():
                widget.destroy()
            self.show_welcome_message()

def main():
    """Main function"""
    print("="*50)
    print("🚀 AI Learning Assistant")
    print("="*50)
    
    # Print system info
    import sys
    print(f"🐍 Python: {sys.version}")
    print(f"📚 NLTK: {'✅ Ready' if NLTK_READY else '❌ Not ready'}")
    print(f"📚 scikit-learn: {'✅' if SKLEARN_AVAILABLE else '❌'} (optional)")
    print("="*50)
    
    # Create and run GUI
    root = tk.Tk()
    app = ModernChatbotGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()