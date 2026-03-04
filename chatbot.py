"""
Professional Rule-Based Chatbot v3.0
Advanced chatbot with NLP-style intent classification, context awareness, 
conversation logging, safe math parser, multi-step conversations, and knowledge base.
"""

import datetime
import random
import re
import os
import json


# ==================== CONFIGURATION ====================
class ChatbotConfig:
    """Configuration for the chatbot"""
    BOT_NAME = "ChatBot"
    VERSION = "3.0"
    LOG_FILE = "conversation_log.txt"


# ==================== KNOWLEDGE BASE ====================
class KnowledgeBase:
    """Basic knowledge base for the chatbot"""
    
    def __init__(self):
        self.facts = {
            "python": "Python is a high-level programming language known for its simplicity and readability.",
            "programming": "Programming is the process of creating instructions for computers to execute.",
            "ai": "Artificial Intelligence (AI) is the simulation of human intelligence by machines.",
            "machine learning": "Machine Learning is a subset of AI that enables computers to learn from data.",
            "chatbot": "A chatbot is a software application that simulates human conversation.",
            "python creator": "Python was created by Guido van Rossum and first released in 1991.",
            "capital of france": "The capital of France is Paris.",
            "capital of usa": "The capital of the United States is Washington, D.C.",
            "largest planet": "Jupiter is the largest planet in our solar system.",
            "fastest animal": "The cheetah is the fastest land animal, reaching speeds up to 70 mph.",
            "water": "Water boils at 100°C (212°F) and freezes at 0°C (32°F).",
            "sun": "The Sun is a star at the center of our solar system.",
            "earth": "Earth is the third planet from the Sun and the only known planet with life.",
            "moon": "The Moon is Earth's only natural satellite.",
            "internet": "The Internet is a global network of computers that communicate using standard protocols."
        }
        
        self.categories = {
            "science": ["water", "sun", "earth", "moon"],
            "technology": ["python", "programming", "ai", "machine learning", "chatbot", "internet"],
            "geography": ["capital of france", "capital of usa", "largest planet", "fastest animal"],
            "space": ["sun", "earth", "moon", "largest planet"]
        }
    
    def search(self, query):
        """Search the knowledge base for an answer"""
        query = query.lower()
        
        # Direct fact lookup
        for key, value in self.facts.items():
            if key in query or query in key:
                return value
        
        return None
    
    def get_category_facts(self, category):
        """Get all facts in a category"""
        if category in self.categories:
            facts = []
            for key in self.categories[category]:
                facts.append(f"• {key}: {self.facts[key]}")
            return "\n".join(facts)
        return None


# ==================== INTENT CLASSIFIER ====================
class IntentClassifier:
    """Mini NLP Engine for intent classification"""
    
    def __init__(self):
        # Define intents with their patterns and responses
        self.intents = {
            "greeting": {
                "patterns": ["hello", "hi", "hey", "greetings", "good morning", "good evening", "what's up"],
                "context": "casual"
            },
            "farewell": {
                "patterns": ["bye", "goodbye", "see you", "farewell", "take care", "good night", "later"],
                "context": "closing"
            },
            "question": {
                "patterns": ["what", "who", "where", "when", "why", "how", "?"],
                "context": "inquiry"
            },
            "math": {
                "patterns": ["add", "plus", "minus", "subtract", "multiply", "divide", "times", "+", "-", "*", "/"],
                "context": "calculation"
            },
            "emotion_positive": {
                "patterns": ["great", "awesome", "amazing", "love", "happy", "fantastic"],
                "context": "positive"
            },
            "emotion_negative": {
                "patterns": ["bad", "sad", "terrible", "hate", "angry", "upset"],
                "context": "negative"
            },
            "action": {
                "patterns": ["tell", "show", "give", "do", "make", "create"],
                "context": "request"
            },
            "confirmation": {
                "patterns": ["yes", "yeah", "no", "nope", "sure", "okay"],
                "context": "response"
            }
        }
        
        self.intent_weights = {
            "greeting": 1.0,
            "farewell": 1.0,
            "math": 0.9,
            "question": 0.5,
            "emotion_positive": 0.7,
            "emotion_negative": 0.7,
            "action": 0.6,
            "confirmation": 0.8
        }
    
    def classify(self, text):
        """Classify the intent of user input"""
        text = text.lower()
        scores = {}
        
        for intent, data in self.intents.items():
            score = 0
            for pattern in data["patterns"]:
                if pattern in text:
                    score += self.intent_weights.get(intent, 0.5)
            scores[intent] = score
        
        # Get the intent with highest score
        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return "unknown"
    
    def get_intent_confidence(self, text):
        """Get confidence score for the classified intent"""
        text = text.lower()
        scores = {}
        
        for intent, data in self.intents.items():
            score = 0
            for pattern in data["patterns"]:
                if pattern in text:
                    score += self.intent_weights.get(intent, 0.5)
            scores[intent] = score
        
        if max(scores.values()) > 0:
            return max(scores.values()) / sum(scores.values()) if sum(scores.values()) > 0 else 0
        return 0


# ==================== CONTEXT MANAGER ====================
class ContextManager:
    """Manage conversation context for intelligent responses"""
    
    def __init__(self):
        self.stack = []
        self.current_topic = None
        self.waiting_for_response = False
        self.pending_question = None
        self.topic_history = []
    
    def push_context(self, topic, metadata=None):
        """Push a new context onto the stack"""
        context = {
            "topic": topic,
            "metadata": metadata or {},
            "timestamp": datetime.datetime.now().isoformat()
        }
        self.stack.append(context)
        self.current_topic = topic
        if len(self.stack) > 5:
            self.stack.pop(0)
    
    def pop_context(self):
        """Pop the current context"""
        if self.stack:
            return self.stack.pop()
        return None
    
    def get_context(self):
        """Get current context"""
        return self.stack[-1] if self.stack else None
    
    def set_waiting(self, question):
        """Set that we're waiting for user response"""
        self.waiting_for_response = True
        self.pending_question = question
    
    def clear_waiting(self):
        """Clear waiting state"""
        self.waiting_for_response = False
        self.pending_question = None
    
    def add_to_history(self, topic):
        """Add topic to history"""
        self.topic_history.append(topic)
        if len(self.topic_history) > 10:
            self.topic_history.pop(0)
    
    def get_last_topics(self, n=3):
        """Get last n topics discussed"""
        return self.topic_history[-n:] if len(self.topic_history) >= n else self.topic_history


# ==================== MULTI-STEP CONVERSATION HANDLER ====================
class MultiStepHandler:
    """Handle multi-step conversations"""
    
    def __init__(self):
        self.conversations = {}
        self.step_handlers = {
            "name_ask": self._handle_name_step,
            "math_problem": self._handle_math_step,
            "opinion": self._handle_opinion_step
        }
    
    def start_conversation(self, conversation_type, initial_data=None):
        """Start a new multi-step conversation"""
        self.conversations[conversation_type] = {
            "step": 0,
            "data": initial_data or {},
            "active": True
        }
        return self.step_handlers.get(conversation_type, self._default_handler)(0, initial_data)
    
    def continue_conversation(self, conversation_type, user_input):
        """Continue a multi-step conversation"""
        if conversation_type not in self.conversations:
            return None, False
        
        conv = self.conversations[conversation_type]
        if not conv["active"]:
            return None, False
        
        result, should_continue = self.step_handlers.get(conversation_type, self._default_handler)(
            conv["step"] + 1, 
            user_input,
            conv["data"]
        )
        
        if should_continue:
            conv["step"] += 1
            conv["data"]["last_response"] = user_input
        else:
            conv["active"] = False
            del self.conversations[conversation_type]
        
        return result, should_continue
    
    def _handle_name_step(self, step, data):
        """Handle name introduction conversation"""
        if step == 0:
            return "What is your name?", True
        elif step == 1:
            return f"Nice to meet you, {data.get('name', 'there')}!", False
        return None, False
    
    def _handle_math_step(self, step, data):
        """Handle math problem conversation"""
        if step == 0:
            return "What mathematical operation would you like to perform? (add, subtract, multiply, divide)", True
        elif step == 1:
            data["operation"] = data.get("last_response", "").lower()
            return "Great! Now tell me the first number.", True
        elif step == 2:
            data["num1"] = data.get("last_response", "")
            return "And the second number?", True
        elif step == 3:
            try:
                num1 = float(data.get("num1", 0))
                num2 = float(data.get("last_response", 0))
                op = data.get("operation", "")
                
                if "add" in op or "plus" in op:
                    result = num1 + num2
                elif "subtract" in op or "minus" in op:
                    result = num1 - num2
                elif "multiply" in op or "times" in op:
                    result = num1 * num2
                elif "divide" in op:
                    result = num1 / num2 if num2 != 0 else "undefined (cannot divide by zero)"
                else:
                    result = "unknown operation"
                
                return f"The result is: {result}", False
            except:
                return "Sorry, I couldn't perform that calculation.", False
        return None, False
    
    def _handle_opinion_step(self, step, data):
        """Handle opinion gathering conversation"""
        if step == 0:
            return "What would you like to know my opinion about?", True
        elif step == 1:
            topic = data.get("last_response", "that")
            opinions = [
                f"That's an interesting topic! I think {topic} is something everyone should learn about.",
                f"Regarding {topic}, I believe it's quite fascinating!",
                f"Oh, {topic}! That's a great subject to discuss."
            ]
            return random.choice(opinions), False
        return None, False
    
    def _default_handler(self, step, data):
        """Default handler for unknown conversation types"""
        return None, False
    
    def is_active(self, conversation_type):
        """Check if a conversation is active"""
        return conversation_type in self.conversations and self.conversations[conversation_type]["active"]


# ==================== SAFE MATH PARSER ====================
class SafeMathParser:
    """Safe mathematical expression evaluator"""
    
    def __init__(self):
        self.allowed_chars = set('0123456789+-*/.() ')
        self.max_number = 1e15
    
    def evaluate(self, expression):
        """Safely evaluate a mathematical expression"""
        try:
            sanitized = ''.join(c for c in expression if c in self.allowed_chars)
            
            dangerous = ['__', 'eval', 'exec', 'import', 'os', 'sys']
            if any(d in sanitized.lower() for d in dangerous):
                return "Expression contains unsafe characters."
            
            if not re.match(r'^[\d\s\+\-\*\/\.\(\)]+$', sanitized):
                return "Invalid expression. Use numbers and +, -, *, / only."
            
            if '/0' in sanitized.replace(' ', ''):
                return "Cannot divide by zero."
            
            result = eval(sanitized, {"__builtins__": {}}, {})
            
            if abs(result) > self.max_number:
                return f"Result too large (max: {self.max_number})"
            
            if isinstance(result, float):
                result = round(result, 10)
                if result == int(result):
                    result = int(result)
            
            return str(result)
        
        except ZeroDivisionError:
            return "Cannot divide by zero."
        except SyntaxError:
            return "Invalid expression syntax."
        except Exception as e:
            return f"Could not evaluate: {str(e)}"
    
    def parse_math_from_text(self, text):
        """Extract and evaluate math from natural text"""
        text_lower = text.lower()
        
        patterns = [
            (r'(\d+\.?\d*)\s*plus\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) + float(m.group(2)))),
            (r'(\d+\.?\d*)\s*\+\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) + float(m.group(2)))),
            (r'(\d+\.?\d*)\s*minus\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) - float(m.group(2)))),
            (r'(\d+\.?\d*)\s*-\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) - float(m.group(2)))),
            (r'(\d+\.?\d*)\s*times\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) * float(m.group(2)))),
            (r'(\d+\.?\d*)\s*\*\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) * float(m.group(2)))),
            (r'(\d+\.?\d*)\s*divided\s*by\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) / float(m.group(2)) if float(m.group(2)) != 0 else "undefined")),
            (r'(\d+\.?\d*)\s*/\s*(\d+\.?\d*)', lambda m: str(float(m.group(1)) / float(m.group(2)) if float(m.group(2)) != 0 else "undefined")),
        ]
        
        for pattern, handler in patterns:
            match = re.search(pattern, text_lower)
            if match:
                try:
                    result = handler(match)
                    return f"The answer is {result}!"
                except:
                    pass
        
        return None


# ==================== CONVERSATION LOGGER ====================
class ConversationLogger:
    """Log conversations to file"""
    
    def __init__(self, filename=ChatbotConfig.LOG_FILE):
        self.filename = filename
        self.session_start = datetime.datetime.now()
    
    def log(self, role, message):
        """Log a message to file"""
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] {role}: {message}\n"
        
        try:
            with open(self.filename, 'a', encoding='utf-8') as f:
                f.write(log_entry)
        except Exception as e:
            print(f"Warning: Could not log to file: {e}")
    
    def log_session_start(self):
        """Log session start"""
        header = f"\n{'='*50}\n"
        header += f"Chat Session Started: {self.session_start.strftime('%Y-%m-%d %H:%M:%S')}\n"
        header += f"{'='*50}\n"
        
        try:
            with open(self.filename, 'a', encoding='utf-8') as f:
                f.write(header)
        except:
            pass
    
    def log_session_end(self):
        """Log session end"""
        session_end = datetime.datetime.now()
        duration = session_end - self.session_start
        footer = f"\n{'='*50}\n"
        footer += f"Chat Session Ended: {session_end.strftime('%Y-%m-%d %H:%M:%S')}\n"
        footer += f"Duration: {duration}\n"
        footer += f"{'='*50}\n"
        
        try:
            with open(self.filename, 'a', encoding='utf-8') as f:
                f.write(footer)
        except:
            pass


# ==================== DATA & RESPONSES ====================
class ResponseData:
    """Store all responses for the chatbot"""
    
    GREETINGS = [
        "Hello! How can I help you today?",
        "Hi there! What can I do for you?",
        "Hey! Nice to see you!",
        "Greetings! How are you doing?",
        "Good day! What would you like to talk about?"
    ]
    
    HOW_ARE_YOU = [
        "I'm doing great, thanks for asking!",
        "I'm fine! How about yourself?",
        "Doing well! Hope you're having a good day!",
        "Great! Thanks for checking in!"
    ]
    
    FAREWELLS = [
        "Goodbye! It was nice talking to you!",
        "Bye! Take care!",
        "See you later! Have a great day!",
        "Farewell! Come back soon!",
        "Goodbye! It was nice chatting with you!"
    ]
    
    THANK_YOU = [
        "You're welcome! Happy to help!",
        "No problem! That's what I'm here for!",
        "You're welcome! Any time!",
        "Glad I could help!"
    ]
    
    HELP_MENU = """
╔═══════════════════════════════════════════════════════════╗
║              CHATBOT v3.0 - COMMANDS & TOPICS              ║
╠═══════════════════════════════════════════════════════════╣
║  👋 GREETINGS: hello, hi, hey, good morning               ║
║  ❓ QUESTIONS: who are you, what can you do, tell me about║
║  ⏰ TIME/DATE: what time is it, what's the date           ║
║  🧮 MATH: add 5 plus 3, 10 minus 5, 4 times 5            ║
║  📚 KNOWLEDGE: tell me about python, what is ai           ║
║  😄 FUN: tell me a joke, what's your favorite color       ║
║  💾 LOG: save conversation, show history                   ║
║  🚪 EXIT: bye, goodbye, exit, quit                       ║
║  ❓ HELP: show this menu                                  ║
╚═══════════════════════════════════════════════════════════╝
    """.strip()
    
    JOKES = [
        "Why don't scientists trust atoms? Because they make up everything! 😄",
        "Why did the scarecrow win an award? Because he was outstanding in his field! 🌾",
        "What do you call a fake noodle? An impasta! 🍝",
        "Why don't eggs tell jokes? They'd crack each other up! 🥚",
        "What did the ocean say to the beach? Nothing, it just waved! 🌊",
        "Why did the math book look so sad? Because it had too many problems! 📚",
        "What do you call a bear with no teeth? A gummy bear! 🐻",
        "How does a penguin build its house? Igloos it together! 🐧"
    ]
    
    COLORS = [
        "I like blue! It's calming and represents the digital sky!",
        "I love all colors, but blue is my favorite!",
        "Blue for sure! It's the color of technology!"
    ]


# ==================== CONVERSATION MEMORY ====================
class ConversationMemory:
    """Store conversation history for basic AI feel"""
    
    def __init__(self, max_memory=20):
        self.messages = []
        self.max_memory = max_memory
        self.last_topic = None
        self.user_name = None
    
    def add_message(self, role, message):
        """Add a message to conversation history"""
        self.messages.append({"role": role, "message": message, "timestamp": datetime.datetime.now().isoformat()})
        if len(self.messages) > self.max_memory:
            self.messages.pop(0)
    
    def set_user_name(self, name):
        """Store user's name"""
        self.user_name = name
        self.last_topic = "name_introduction"
    
    def set_last_topic(self, topic):
        """Track the last topic discussed"""
        self.last_topic = topic
    
    def get_context(self):
        """Get conversation context"""
        return {
            "messages": self.messages,
            "last_topic": self.last_topic,
            "user_name": self.user_name
        }
    
    def get_recent_messages(self, n=5):
        """Get n most recent messages"""
        return self.messages[-n:] if len(self.messages) >= n else self.messages


# ==================== HELPER FUNCTIONS ====================
def contains_keyword(text, keywords):
    """Check if text contains any of the keywords"""
    text = text.lower()
    for keyword in keywords:
        if keyword.lower() in text:
            return True
    return False


def detect_sentiment(text):
    """Simple sentiment detection with word boundaries"""
    text_lower = text.lower()
    positive_words = ['good', 'great', 'awesome', 'amazing', 'love', 'like', 'happy', 'excellent', 'wonderful', 'fantastic']
    negative_words = ['bad', 'sad', 'terrible', 'awful', 'hate', 'angry', 'upset', 'worst', 'horrible']
    
    for word in positive_words:
        if re.search(r'\b' + word + r'\b', text_lower):
            return "positive"
    
    for word in negative_words:
        if re.search(r'\b' + word + r'\b', text_lower):
            return "negative"
    
    return "neutral"


def get_sentiment_response(sentiment):
    """Respond based on detected sentiment"""
    if sentiment == "positive":
        return random.choice(["That's great to hear! 😊", "I'm happy to know you're feeling good!", "Awesome! Your positivity is contagious!"])
    elif sentiment == "negative":
        return random.choice(["I'm sorry you're feeling that way. 😔", "Things will get better! Stay strong!", "I'm here to help! Want to talk about it?"])
    return None


# ==================== MAIN CHATBOT FUNCTION ====================
def get_bot_response(user_input, memory, context, multi_step, knowledge_base, intent_classifier, logger):
    """Main function to get bot response"""
    text = user_input.lower().strip()
    
    if not text:
        return "Please say something!"
    
    logger.log("User", user_input)
    memory.add_message("user", user_input)
    intent = intent_classifier.classify(text)
    
    # Exit commands
    if contains_keyword(text, ['exit', 'quit', 'stop', 'close']):
        memory.set_last_topic("exit")
        logger.log("Bot", random.choice(ResponseData.FAREWELLS))
        return random.choice(ResponseData.FAREWELLS)
    
    # Check for multi-step conversation
    for conv_type in ["name_ask", "math_problem", "opinion"]:
        if multi_step.is_active(conv_type):
            response, should_continue = multi_step.continue_conversation(conv_type, user_input)
            if response:
                logger.log("Bot", response)
                return response
    
    # Help menu
    if contains_keyword(text, ['help', 'commands', 'menu']):
        memory.set_last_topic("help")
        logger.log("Bot", ResponseData.HELP_MENU)
        return ResponseData.HELP_MENU
    
    # Logging commands
    if contains_keyword(text, ['save conversation', 'log']):
        memory.set_last_topic("logging")
        logger.log("Bot", "Your conversation is being saved!")
        return "Your conversation is being saved to file. You can find it in the same folder as this script."
    
    if contains_keyword(text, ['show history', 'conversation history']):
        memory.set_last_topic("history")
        recent = memory.get_recent_messages(5)
        history = "\n".join([f"{m['role']}: {m['message']}" for m in recent])
        logger.log("Bot", f"History:\n{history}")
        return f"Here are our recent messages:\n{history}"
    
    # Time
    if contains_keyword(text, ['what time', "what's time", 'tell me the time']):
        current_time = datetime.datetime.now().strftime("%I:%M %p")
        memory.set_last_topic("time")
        context.add_to_history("time")
        logger.log("Bot", f"The current time is {current_time}.")
        return f"The current time is {current_time}."
    
    # Date
    if contains_keyword(text, ["what's the date", 'what is the date', 'what day is it']):
        current_date = datetime.datetime.now().strftime("%A, %B %d, %Y")
        memory.set_last_topic("date")
        context.add_to_history("date")
        logger.log("Bot", f"Today is {current_date}.")
        return f"Today is {current_date}."
    
    # Math
    math_parser = SafeMathParser()
    math_result = math_parser.parse_math_from_text(text)
    if math_result:
        memory.set_last_topic("math")
        context.add_to_history("math")
        logger.log("Bot", math_result)
        return math_result
    
    # Knowledge base
    if contains_keyword(text, ['tell me about', 'what is', 'what is a', 'who is', 'explain', 'define']):
        topic_match = re.search(r'(?:tell me about|what is|who is|explain|define)\s+(.+)', text)
        if topic_match:
            topic = topic_match.group(1).strip()
            topic = topic.replace('?', '').strip()
            result = knowledge_base.search(topic)
            if result:
                memory.set_last_topic("knowledge")
                context.add_to_history("knowledge")
                logger.log("Bot", result)
                return result
    
    # Name introduction
    name_keywords = ['my name is', 'i am', "i'm", 'call me']
    if contains_keyword(text, name_keywords):
        name_match = re.search(r"(?:my name is|i am|i'm|call me)\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)*)", text)
        if name_match:
            name = name_match.group(1).strip()
            memory.set_user_name(name)
            context.push_context("name_introduction", {"name": name})
            logger.log("Bot", f"Nice to meet you, {name}! I'll remember that!")
            return f"Nice to meet you, {name}! I'll remember that!"
        return "Nice to meet you! What's your name?"
    
    # Use remembered name
    if memory.user_name and contains_keyword(text, ['hello', 'hi', 'hey']):
        logger.log("Bot", f"Hello {memory.user_name}! How can I help you today?")
        return f"Hello {memory.user_name}! How can I help you today?"
    
    # Context awareness
    last_topics = context.get_last_topics(3)
    if contains_keyword(text, ['it', 'that', 'this']) and last_topics:
        last_topic = last_topics[-1]
        if last_topic == "math":
            logger.log("Bot", "Would you like to do another calculation?")
            return "Would you like to do another calculation?"
        elif last_topic == "joke":
            logger.log("Bot", "Want to hear another joke?")
            return "Want to hear another joke?"
    
    # Main response logic
    if contains_keyword(text, ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good evening']):
        memory.set_last_topic("greeting")
        context.push_context("greeting")
        context.add_to_history("greeting")
        response = random.choice(ResponseData.GREETINGS)
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['how are you', 'how do you do', "how's it going"]):
        memory.set_last_topic("how_are_you")
        context.push_context("how_are_you")
        context.add_to_history("how_are_you")
        response = random.choice(ResponseData.HOW_ARE_YOU)
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['your name', 'who are you', 'what are you']):
        memory.set_last_topic("identity")
        context.push_context("identity")
        context.add_to_history("identity")
        response = f"I'm {ChatbotConfig.BOT_NAME} v{ChatbotConfig.VERSION}, your intelligent assistant!"
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['thank', 'thanks']):
        memory.set_last_topic("thanks")
        context.push_context("thanks")
        response = random.choice(ResponseData.THANK_YOU)
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['joke', 'laugh', 'funny', 'make me laugh']):
        memory.set_last_topic("joke")
        context.push_context("joke")
        context.add_to_history("joke")
        response = random.choice(ResponseData.JOKES)
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['favorite color', 'favourite color', 'your color']):
        memory.set_last_topic("color")
        context.push_context("color")
        response = random.choice(ResponseData.COLORS)
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['how old', 'your age']):
        memory.set_last_topic("age")
        context.push_context("age")
        response = "I was just created, so I'm brand new! Age is just a number for bots."
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['where from', 'your location', 'where do you live']):
        memory.set_last_topic("location")
        context.push_context("location")
        response = "I exist in the digital world, so I'm everywhere and nowhere!"
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['who created', 'who made', 'your creator', 'who built']):
        memory.set_last_topic("creator")
        context.push_context("creator")
        response = "I was created by a developer using Python! Pretty cool, right?"
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['nice to meet', 'pleased to meet', 'good to meet']):
        memory.set_last_topic("greeting")
        response = "Nice to meet you too! I'm here to assist you!"
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['yes', 'yeah', 'yep', 'sure', 'okay']):
        memory.set_last_topic("affirmation")
        response = "Great! I'm glad we agree!"
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['no', 'nope', 'nah', 'not really']):
        memory.set_last_topic("negation")
        response = "That's okay! We can talk about something else."
        logger.log("Bot", response)
        return response
    
    if contains_keyword(text, ['bye', 'goodbye', 'see you', 'farewell', 'take care', 'good night']):
        memory.set_last_topic("farewell")
        context.push_context("farewell")
        context.add_to_history("farewell")
        response = random.choice(ResponseData.FAREWELLS)
        logger.log("Bot", response)
        return response
    
    # Sentiment detection (fallback)
    if not text.endswith('?') and not any(text.startswith(prefix) for prefix in ['what', 'how', 'who', 'when', 'where', 'why', 'do', 'can', 'is', 'are', 'will', 'would', 'could', 'should', 'tell', 'show', 'give']):
        sentiment = detect_sentiment(text)
        response = get_sentiment_response(sentiment)
        if response:
            logger.log("Bot", response)
            return response
    
    # Default response
    memory.set_last_topic("unknown")
    responses = [
        "I'm not sure I understood that. Try saying 'help' to see what I can do!",
        "Interesting! Tell me more about that, or say 'help' for options.",
        "I didn't catch that. Would you like to try 'help'?",
        "That's fascinating! But I'm not sure how to respond. Try 'help'!"
    ]
    response = random.choice(responses)
    logger.log("Bot", response)
    return response


def start_chatbot():
    """Start the chatbot with all features"""
    memory = ConversationMemory()
    context = ContextManager()
    multi_step = MultiStepHandler()
    knowledge_base = KnowledgeBase()
    intent_classifier = IntentClassifier()
    logger = ConversationLogger()
    
    logger.log_session_start()
    
    print("=" * 60)
    print(f"  🤖 Welcome to {ChatbotConfig.BOT_NAME} v{ChatbotConfig.VERSION}!")
    print("=" * 60)
    print("  Type 'help' to see all commands or 'bye' to exit.")
    print("  Features: NLP Intent • Context • Memory • Knowledge Base")
    print("            Math Parser • Multi-step • Conversation Logging")
    print("=" * 60)
    print()
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if not user_input:
                continue
            
            response = get_bot_response(
                user_input, 
                memory, 
                context, 
                multi_step, 
                knowledge_base, 
                intent_classifier,
                logger
            )
            
            memory.add_message("bot", response)
            print(f"Bot: {response}")
            print()
            
            text = user_input.lower()
            if any(keyword in text for keyword in ['exit', 'quit', 'bye', 'goodbye', 'stop', 'close']):
                print("\n" + "=" * 40)
                print("  Thanks for chatting! Have a great day! 👋")
                print("=" * 40)
                break
                
        except KeyboardInterrupt:
            print("\n\nChatbot shutting down. Goodbye!")
            break
    
    logger.log_session_end()


if __name__ == "__main__":
    start_chatbot()
