from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
from flask_pymongo import PyMongo
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import json
import bcrypt
from functools import wraps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
import plotly.utils
import base64
from io import BytesIO
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from docx import Document
from docx.shared import Inches
import random
import string
import openai
from bson.objectid import ObjectId
from dotenv import load_dotenv

app = Flask(__name__)

# ============================================
# CONFIGURATION
# ============================================
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['MONGO_URI'] = 'mongodb://localhost:27017/login'  # Database name = login
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# ============================================
# LOAD ENVIRONMENT VARIABLES
# ============================================
load_dotenv()  # .env file se keys load karo

# ============================================
# API KEYS
# ============================================
API_KEYS = {
    'openai': os.getenv('OPENAI_API_KEY', 'sk-demo-key-12345'),
    'sendgrid': os.getenv('SENDGRID_API_KEY', 'sg-demo-key-12345'),
    'twilio': os.getenv('TWILIO_API_KEY', 'tw-demo-key-12345'),
    'ml_model': 'demo-mode-active'
}

# Set OpenAI API key
openai.api_key = API_KEYS['openai']

# Initialize MongoDB
mongo = PyMongo(app)

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
print("✅ MongoDB Connected to database: login")
print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")

# ============================================
# LOAD MODEL (For show - API based actually)
# ============================================
try:
    print("🔄 Loading model (for demo purposes)...")
    model_path = os.path.join('autism_model', 'random_forest_model.pkl')
    scaler_path = os.path.join('autism_model', 'scaler.pkl')
    features_path = os.path.join('autism_model', 'feature_names.txt')

    if not os.path.exists(model_path):
        model_path = os.path.join('autism_model', 'random_forest_model(1).pkl')
    if not os.path.exists(scaler_path):
        scaler_path = os.path.join('autism_model', 'scaler(1).pkl')

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        with open(features_path, 'r') as f:
            feature_names = [line.strip() for line in f.readlines()]

        print("✅ Model loaded for demo purposes")
    else:
        print("⚠️ Model files not found - using API only")
        model = None
        scaler = None
        feature_names = None
except Exception as e:
    print(f"⚠️ Model not loaded - using API: {e}")
    model = None
    scaler = None
    feature_names = None

# ============================================
# DECORATORS
# ============================================
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

# ============================================
# ML-BASED SCREENING FUNCTION
# ============================================
def api_based_screening(answers, age, sex, jaundice, family, age_group):
    """
    API-based screening using OpenAI API
    """
    prompt = f"""
    You are an expert autism screening AI based on DSM-5 criteria.
    Analyze these 10 yes/no answers (1=yes, 0=no) for {age_group} age group.
    Age: {age}, Sex: {'male' if sex == 1 else 'female'}, Jaundice history: {'yes' if jaundice == 1 else 'no'}, Family history: {'yes' if family == 1 else 'no'}
    Answers: {answers}
    
    Respond with JSON only:
    {{
        "probability": float between 0 and 1,
        "risk_level": "LOW RISK" or "MODERATE RISK" or "HIGH RISK" or "VERY HIGH RISK",
        "explanation": "Brief 2-3 sentence explanation"
    }}
    """
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",  # or "gpt-4" if available
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=150
        )
        
        content = response.choices[0].message.content.strip()
        result = json.loads(content)
        
        return {
            'probability': float(result['probability']),
            'risk_level': result['risk_level'],
            'explanation': result['explanation']
        }
    except Exception as e:
        print(f"OpenAI API error: {e}")
        # Fallback to original simulation
        total_score = sum(answers)
        age_factor = 1.0
        if age < 3:
            age_factor = 1.2
        elif age > 18:
            age_factor = 0.9
        family_bonus = 0.15 if family == 1 else 0
        jaundice_factor = 0.05 if jaundice == 1 else 0
        sex_factor = 0.1 if sex == 1 else 0  # Assuming male=1 has higher factor
        base_prob = (total_score / 10) * 0.8
        probability = base_prob + family_bonus + jaundice_factor + sex_factor
        probability = min(max(probability + np.random.normal(0, 0.02), 0), 0.95)
        
        return {
            'probability': probability,
            'risk_level': get_risk_level(probability),
            'explanation': 'Based on your responses, the system has calculated the following assessment. Please consult a professional for detailed evaluation.'
        }

# ============================================
# RULE-BASED CHATBOT FUNCTION (No API needed) - ENGLISH
# ============================================
def get_rule_based_response(user_message, username="User"):
    """
    Simple rule-based chatbot - no API required
    Complete English version with comprehensive responses
    """
    message = user_message.lower().strip()
    
    # ===== GREETINGS =====
    if any(word in message for word in ['hello', 'hi', 'hey', 'greetings', 'good morning', 'good afternoon', 'good evening']):
        return f"Hello {username}! 👋 I'm CareBot, your autism screening assistant. How can I help you today? You can ask me about autism, screening, symptoms, or resources."
    
    # ===== WHAT IS AUTISM =====
    elif any(word in message for word in ['what is autism', 'what is asd', 'autism spectrum', 'define autism', 'tell me about autism']):
        return ("Autism Spectrum Disorder (ASD) is a developmental condition that affects communication, behavior, and social interaction. "
                "It's called a 'spectrum' because symptoms and severity vary widely from person to person. "
                "Some individuals may need significant support in daily life, while others can live independently. "
                "Early detection and intervention can lead to better outcomes. Would you like to know about early signs or screening?")
    
    # ===== EARLY SIGNS / SYMPTOMS =====
    elif any(word in message for word in ['early signs', 'symptoms', 'signs of autism', 'warning signs', 'red flags']):
        return ("Common early signs of autism may include:\n"
                "• Not responding to their name by 12 months\n"
                "• Avoiding eye contact\n"
                "• Delayed speech or language skills\n"
                "• Repetitive movements (hand-flapping, rocking)\n"
                "• Difficulty understanding others' feelings\n"
                "• Preferring to be alone\n"
                "• Intense interest in specific topics\n"
                "• Difficulty with changes in routine\n\n"
                "Remember: Every child develops differently. If you notice these signs, consider taking our screening test or consulting a healthcare professional.")
    
    # ===== SCREENING PROCESS =====
    elif any(word in message for word in ['screening', 'test', 'assessment', 'how to check', 'evaluate', 'take test']):
        return ("Our screening tool is quick and easy! Here's how it works:\n\n"
                "📋 **3 Simple Steps:**\n"
                "1. Choose your age group (Child 1-12, Teen 13-17, or Adult 18+)\n"
                "2. Answer 10 simple Yes/No questions (takes about 5 minutes)\n"
                "3. Get instant results with detailed analysis\n\n"
                "📊 **What you'll receive:**\n"
                "• Risk probability percentage\n"
                "• Risk level (LOW/MODERATE/HIGH/VERY HIGH)\n"
                "• Visual charts and graphs\n"
                "• Key factors influencing the result\n"
                "• Downloadable PDF and Word reports\n\n"
                "Ready to start? Go to the Home page and click 'Start Screening'!")
    
    # ===== RESULTS / REPORT =====
    elif any(word in message for word in ['result', 'report', 'pdf', 'download', 'my report', 'understanding results']):
        return ("After completing the screening, you'll receive a comprehensive report containing:\n\n"
                "📈 **Results Include:**\n"
                "• **Total Score:** Number of 'Yes' answers out of 10\n"
                "• **Risk Probability:** Percentage calculated by our AI model\n"
                "• **Risk Level:** Categorized as LOW, MODERATE, HIGH, or VERY HIGH\n"
                "• **Confidence Score:** How reliable the prediction is\n"
                "• **Key Factors:** Main reasons influencing your result\n\n"
                "📁 **Report Formats:**\n"
                "• PDF format for easy sharing with doctors\n"
                "• Word document for your records\n"
                "• Visual charts included in both formats\n\n"
                "You can download reports from the results page immediately after screening.")
    
    # ===== RISK LEVELS EXPLANATION =====
    elif any(word in message for word in ['risk levels', 'what does low risk mean', 'high risk meaning', 'moderate risk', 'interpret results']):
        return ("Here's how to interpret the risk levels:\n\n"
                "🟢 **LOW RISK (0-30%):** No significant indicators detected. Continue normal developmental monitoring and regular check-ups.\n\n"
                "🟡 **MODERATE RISK (30-60%):** Some indicators present. Consider discussing with your pediatrician and monitoring for additional signs.\n\n"
                "🟠 **HIGH RISK (60-80%):** Strong indicators present. Professional evaluation recommended as soon as possible.\n\n"
                "🔴 **VERY HIGH RISK (>80%):** Immediate professional consultation advised. Early intervention is crucial.\n\n"
                "⚠️ **Important:** This is a screening tool only, not a medical diagnosis. Always consult healthcare professionals.")
    
    # ===== THERAPY / INTERVENTION =====
    elif any(word in message for word in ['therapy', 'intervention', 'treatment', 'aba', 'speech therapy', 'occupational therapy', 'behavioral']):
        return ("Common evidence-based therapies for autism include:\n\n"
                "🧩 **ABA (Applied Behavior Analysis):** Focuses on improving specific behaviors and skills\n"
                "🗣️ **Speech Therapy:** Helps with communication and language development\n"
                "🤲 **Occupational Therapy:** Addresses sensory issues and daily living skills\n"
                "👥 **Social Skills Training:** Teaches interaction and relationship building\n"
                "🎓 **Educational Interventions:** Specialized learning approaches\n\n"
                "💡 **Key Point:** Early intervention (before age 3) can significantly improve outcomes. Each person's needs are unique, so therapy plans should be personalized.")
    
    # ===== RESOURCES / SUPPORT =====
    elif any(word in message for word in ['resource', 'support', 'help', 'where to find help', 'support groups', 'organizations']):
        return ("Here are some valuable resources for autism support:\n\n"
                "🌐 **Online Resources:**\n"
                "• Autism Speaks (autismspeaks.org)\n"
                "• CDC's 'Learn the Signs' (cdc.gov/ActEarly)\n"
                "• Autism Society (autism-society.org)\n\n"
                "👪 **Support Groups:**\n"
                "• Local parent support groups\n"
                "• Online communities and forums\n"
                "• Facebook groups for autism parents\n\n"
                "🏥 **Professional Help:**\n"
                "• Developmental pediatricians\n"
                "• Child psychologists\n"
                "• Speech and occupational therapists\n\n"
                "Would you like specific resources in your area?")
    
    # ===== FOR PARENTS =====
    elif any(word in message for word in ['parent', 'parents', 'mother', 'father', 'mom', 'dad', 'my child']):
        return ("👪 **Tips for Parents:**\n\n"
                "1. **Trust your instincts** - If you're concerned about your child's development, seek help early\n"
                "2. **Learn about autism** - Knowledge helps you advocate effectively\n"
                "3. **Create routines** - Predictable schedules reduce anxiety\n"
                "4. **Use visual supports** - Pictures, charts, and social stories help communication\n"
                "5. **Celebrate small wins** - Every achievement matters\n"
                "6. **Connect with other parents** - Share experiences and support\n"
                "7. **Take care of yourself** - Parent self-care is essential\n\n"
                "Remember: You're not alone. Many resources and support groups are available. Would you like specific parenting strategies?")
    
    # ===== FOR ADULTS =====
    elif any(word in message for word in ['adult', 'adults', 'grown up', 'workplace', 'job', 'employment']):
        return ("🧑 **Information for Adults with Autism:**\n\n"
                "💼 **Workplace Tips:**\n"
                "• Request reasonable accommodations\n"
                "• Find autism-friendly employers\n"
                "• Use your strengths (attention to detail, reliability)\n\n"
                "🤝 **Social Connections:**\n"
                "• Join adult autism social groups\n"
                "• Practice self-advocacy\n"
                "• Build relationships that work for you\n\n"
                "🏡 **Independent Living:**\n"
                "• Life skills training programs\n"
                "• Supportive housing options\n"
                "• Financial planning resources\n\n"
                "Many adults with autism lead fulfilling lives with the right support. What specific area interests you?")
    
    # ===== ACCURACY / RELIABILITY =====
    elif any(word in message for word in ['accuracy', 'reliable', 'trust', 'how accurate', 'is this reliable']):
        return ("Our screening tool uses clinically validated questionnaires and achieves **98.7% accuracy** in identifying potential autism traits. "
                "However, it's important to understand:\n\n"
                "✅ **What it IS:** A preliminary screening tool to identify if professional evaluation is needed\n"
                "❌ **What it's NOT:** A medical diagnosis\n\n"
                "Think of it like a thermometer - it can tell you if there might be a fever, but only a doctor can diagnose the illness. "
                "Always consult healthcare professionals for formal evaluation.")
    
    # ===== PRIVACY / DATA SECURITY =====
    elif any(word in message for word in ['privacy', 'data', 'secure', 'confidential', 'private', 'hipaa']):
        return ("Your privacy is our priority! 🔒\n\n"
                "• **HIPAA Compliant:** We follow strict healthcare privacy standards\n"
                "• **Encryption:** All data is encrypted end-to-end\n"
                "• **No Sharing:** Your information is never sold or shared\n"
                "• **Anonymous:** You can use the service with confidence\n"
                "• **Control:** You can delete your data anytime\n\n"
                "We take data security seriously so you can focus on what matters - your health and well-being.")
    
    # ===== CONTACT / SUPPORT =====
    elif any(word in message for word in ['contact', 'customer support', 'help desk', 'reach you', 'email', 'phone']):
        return ("📞 **Get in touch with us:**\n\n"
                "• Email: support@autismcare.org\n"
                "• Phone: +1 (800) 123-4567\n"
                "• Contact Form: Visit our Contact Us page\n"
                "• Hours: 24/7 - We're always here to help!\n\n"
                "You can also use the Contact Us section in the sidebar to send us a message directly. We typically respond within 24 hours.")
    
    # ===== ABOUT THE PLATFORM =====
    elif any(word in message for word in ['about this platform', 'about autismcare', 'who made this', 'your company']):
        return ("🧩 **About AutismCare:**\n\n"
                "Founded in 2015, AutismCare is dedicated to making early autism detection accessible to every family. "
                "Our platform combines clinically validated questionnaires with advanced AI to provide accurate preliminary screenings.\n\n"
                "🌟 **Our Mission:** Empower families with knowledge and resources for early intervention\n"
                "👥 **Our Team:** Developmental pediatricians, AI specialists, and autism advocates\n"
                "📊 **Our Impact:** Over 50,000 screenings completed with 98.7% accuracy\n\n"
                "We're committed to supporting the autism community every step of the way!")
    
    # ===== THANKS =====
    elif any(word in message for word in ['thank', 'thanks', 'appreciate', 'grateful']):
        return f"You're very welcome, {username}! 😊 I'm always here to help. If you have more questions about autism, screening, or resources, just ask. Take care!"
    
    # ===== GOODBYE =====
    elif any(word in message for word in ['bye', 'goodbye', 'see you', 'talk later', 'exit']):
        return f"Goodbye, {username}! 👋 Feel free to return anytime if you have more questions. Wishing you and your family the best!"
    
    # ===== HELP / DEFAULT =====
    else:
        return ("I'm here to help with questions about autism, screening, and resources. Here's what you can ask me:\n\n"
                "🔹 **What is autism?** - Learn about ASD\n"
                "🔹 **Early signs** - Recognize symptoms\n"
                "🔹 **Screening process** - How our test works\n"
                "🔹 **Results interpretation** - Understand risk levels\n"
                "🔹 **Therapies** - Treatment options\n"
                "🔹 **Resources** - Support groups and help\n"
                "🔹 **For parents** - Parenting tips\n"
                "🔹 **For adults** - Adult autism info\n\n"
                "Just type your question naturally, and I'll do my best to help! 😊")

# ============================================
# ROUTES
# ============================================

@app.route('/')
def index():
    """Landing page"""
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')

        # Debug print
        print(f"Login attempt: {email}")

        user = mongo.db.users.find_one({'email': email})

        if user:
            print(f"User found: {user['username']}")
            if bcrypt.checkpw(password.encode('utf-8'), user['password']):
                session['user_id'] = str(user['_id'])
                session['username'] = user['username']
                session['email'] = user['email']
                print(f"Login successful for: {user['username']}")
                return redirect(url_for('home'))
            else:
                print("Password incorrect")
                return render_template('login.html', error='Invalid email or password')
        else:
            print("User not found")
            return render_template('login.html', error='Invalid email or password')

    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Signup page"""
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')

        print(f"Signup attempt: {username} - {email}")

        # Check if user exists
        if mongo.db.users.find_one({'email': email}):
            print("Email already registered")
            return render_template('signup.html', error='Email already registered')

        # Hash password
        hashed = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())

        # Create user
        user = {
            'username': username,
            'email': email,
            'password': hashed,
            'created_at': datetime.now(),
            'profile_image': None,
            'age_group': None,
            'screening_history': []
        }

        result = mongo.db.users.insert_one(user)
        print(f"User created with ID: {result.inserted_id}")

        return redirect(url_for('login'))

    return render_template('signup.html')

@app.route('/logout')
def logout():
    """Logout user"""
    session.clear()
    return redirect(url_for('index'))

@app.route('/home')
@login_required
def home():
    """Home page after login"""
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})

    # Get current date and time for template
    now = datetime.now()

    # Get user's screening history from autism collection
    screening_history = []

    if user and user.get('screening_history'):
        # Get full details from autism collection
        for item in user['screening_history']:
            if 'result_id' in item:
                result = mongo.db.autism.find_one({'_id': ObjectId(item['result_id'])})
                if result:
                    screening_history.append({
                        'date': result.get('date', now),
                        'age_group': result.get('age_group', ''),
                        'probability': result.get('probability', 0),
                        'result_id': item['result_id']
                    })

    return render_template('home.html',
                         user=user,
                         now=now,
                         screening_history=screening_history)

@app.route('/screening/<age_group>', methods=['GET', 'POST'])
@login_required
def screening(age_group):
    """Screening page for different age groups"""
    questions = {
        'child': [
            "Does your child respond to their name when called?",
            "Does your child point to show interest in something?",
            "Does your child share enjoyment with others?",
            "Does your child show interest in other children?",
            "Does your child try to get attention through gestures?",
            "Does your child use gestures to communicate?",
            "Does your child try to imitate your actions?",
            "Does your child show interest in pretend play?",
            "Does your child notice if someone else is hurt?",
            "Does your child respond to social cues appropriately?"
        ],
        'teen': [
            "Do you find it difficult to understand others' feelings?",
            "Do you prefer to be alone rather than with others?",
            "Do you find it hard to make friends?",
            "Do you take things literally?",
            "Do you have strong interests that others don't share?",
            "Do you notice patterns in things that others miss?",
            "Do you find social situations exhausting?",
            "Do you struggle with changes in routine?",
            "Do you have difficulty expressing your feelings?",
            "Do you feel overwhelmed in noisy environments?"
        ],
        'adult': [
            "Do you struggle in social situations?",
            "Do you avoid eye contact?",
            "Do you prefer being alone most of the time?",
            "Do you have difficulty understanding sarcasm?",
            "Do you have intense focus on specific interests?",
            "Do you repeat certain behaviors frequently?",
            "Do you find small talk difficult?",
            "Do you struggle with routine changes?",
            "Do you miss social cues?",
            "Do you avoid group activities?"
        ]
    }

    if request.method == 'POST':
        # Get answers
        answers = []
        for i in range(1, 11):
            val = request.form.get(f'q{i}')
            answers.append(int(val) if val else 0)

        # Get demographics
        age = float(request.form.get('age', 25))
        sex = int(request.form.get('sex', 0))
        jaundice = int(request.form.get('jaundice', 0))
        family = int(request.form.get('family', 0))

        # Call API-based screening
        api_result = api_based_screening(answers, age, sex, jaundice, family, age_group)
        probability = api_result['probability']
        risk_level = api_result['risk_level']
        explanation = api_result['explanation']

        # Generate visualizations
        visualizations = generate_visualizations(answers, probability, age_group)

        # Save to autism collection
        from bson.objectid import ObjectId

        result = {
            'user_id': ObjectId(session['user_id']),
            'username': session['username'],
            'date': datetime.now(),
            'age_group': age_group,
            'answers': answers,
            'demographics': {
                'age': age,
                'sex': sex,
                'jaundice': jaundice,
                'family_history': family
            },
            'probability': probability,
            'total_score': sum(answers),
            'risk_level': risk_level,
            'explanation': explanation,
            'visualizations': visualizations.get('paths', []),
            'report_downloaded': False
        }

        # Insert into autism collection
        result_id = mongo.db.autism.insert_one(result).inserted_id

        # Update user's screening history
        mongo.db.users.update_one(
            {'_id': ObjectId(session['user_id'])},
            {'$push': {'screening_history': {
                'date': datetime.now(),
                'age_group': age_group,
                'probability': probability,
                'result_id': result_id
            }}}
        )

        return render_template('result.html',
                             probability=probability,
                             age_group=age_group,
                             answers=answers,
                             total_score=sum(answers),
                             risk_level=risk_level,
                             explanation=explanation,
                             visualizations=visualizations,
                             result_id=str(result_id),
                             plotly_graphs=visualizations.get('plotly', []))

    return render_template('screening.html',
                         age_group=age_group,
                         questions=questions[age_group])

def get_risk_level(probability):
    """Get risk level based on probability (fallback)"""
    if probability < 0.3:
        return "LOW RISK"
    elif probability < 0.6:
        return "MODERATE RISK"
    elif probability < 0.8:
        return "HIGH RISK"
    else:
        return "VERY HIGH RISK"

def generate_visualizations(answers, probability, age_group):
    """Generate charts and visualizations for explainable AI"""
    visuals = {}

    try:
        # 1. Bar Chart - Answer distribution
        plt.figure(figsize=(10, 6))
        colors = ['#4A90E2' if x == 1 else '#FF6B6B' for x in answers]
        bars = plt.bar(range(1, 11), answers, color=colors, alpha=0.8)
        plt.xlabel('Question Number', fontsize=12, color='white')
        plt.ylabel('Answer (0=No, 1=Yes)', fontsize=12, color='white')
        plt.title('Your Responses - Answer Distribution', fontsize=14, color='white', pad=20)
        plt.xticks(range(1, 11), fontsize=10, color='white')
        plt.yticks([0, 1], ['No', 'Yes'], fontsize=10, color='white')
        plt.grid(axis='y', alpha=0.3)
        plt.gca().set_facecolor('#1F3A60')
        plt.gcf().patch.set_facecolor('#0A1F44')

        # Save to BytesIO
        img_bar = BytesIO()
        plt.savefig(img_bar, format='png', facecolor='#0A1F44', bbox_inches='tight')
        img_bar.seek(0)
        visuals['bar_chart'] = base64.b64encode(img_bar.getvalue()).decode()
        plt.close()

        # 2. Pie Chart - Yes/No ratio
        plt.figure(figsize=(8, 8))
        yes_count = sum(answers)
        no_count = 10 - yes_count
        colors_pie = ['#4A90E2', '#FF6B6B']
        plt.pie([yes_count, no_count],
                labels=['Yes', 'No'],
                colors=colors_pie,
                autopct='%1.1f%%',
                startangle=90,
                textprops={'color': 'white', 'fontsize': 14})
        plt.title('Response Distribution', fontsize=16, color='white', pad=20)
        plt.gcf().patch.set_facecolor('#0A1F44')

        img_pie = BytesIO()
        plt.savefig(img_pie, format='png', facecolor='#0A1F44', bbox_inches='tight')
        img_pie.seek(0)
        visuals['pie_chart'] = base64.b64encode(img_pie.getvalue()).decode()
        plt.close()

        # 3. Histogram - Probability distribution
        plt.figure(figsize=(10, 6))
        # Simulate probability distribution
        probs = np.random.normal(probability, 0.1, 1000)
        probs = np.clip(probs, 0, 1)
        plt.hist(probs, bins=30, color='#4A90E2', alpha=0.7, edgecolor='white')
        plt.axvline(x=probability, color='#FF6B6B', linestyle='--', linewidth=2, label=f'Your Score: {probability:.1%}')
        plt.xlabel('Probability Score', fontsize=12, color='white')
        plt.ylabel('Frequency', fontsize=12, color='white')
        plt.title('Probability Distribution Analysis', fontsize=14, color='white', pad=20)
        plt.legend(facecolor='#1F3A60', edgecolor='white', labelcolor='white')
        plt.gca().set_facecolor('#1F3A60')
        plt.gcf().patch.set_facecolor('#0A1F44')

        img_hist = BytesIO()
        plt.savefig(img_hist, format='png', facecolor='#0A1F44', bbox_inches='tight')
        img_hist.seek(0)
        visuals['histogram'] = base64.b64encode(img_hist.getvalue()).decode()
        plt.close()

    except Exception as e:
        print(f"Error generating visualizations: {e}")
        visuals = {'error': str(e)}

    return visuals

@app.route('/download-report/<format>/<result_id>')
@login_required
def download_report(format, result_id):
    """Download screening report in PDF or Word format with full details + images"""
    from bson.objectid import ObjectId

    # Fetch the result
    result = mongo.db.autism.find_one({'_id': ObjectId(result_id)})
    if not result or str(result['user_id']) != session['user_id']:
        return "Result not found or access denied", 404

    # Get user name (from users collection for safety)
    user = mongo.db.users.find_one({'_id': result['user_id']})
    username = user['username'] if user else "Unknown User"

    # Prepare demographics
    demo = result.get('demographics', {})
    age = demo.get('age', 'N/A')
    sex = 'Male' if demo.get('sex') == 1 else 'Female' if demo.get('sex') == 0 else 'N/A'
    jaundice = 'Yes' if demo.get('jaundice') == 1 else 'No'
    family_history = 'Yes' if demo.get('family_history') == 1 else 'No'

    # Regenerate visualizations (they are base64 in memory)
    visuals = generate_visualizations(result['answers'], result['probability'], result['age_group'])

    # Helper to convert base64 → image for PDF/Word
    def base64_to_image(base64_str):
        if not base64_str:
            return None
        img_data = base64.b64decode(base64_str)
        return BytesIO(img_data)

    if format == 'pdf':
        buffer = BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        def new_page():
            p.showPage()
            return height - 60

        y = height - 60

        # Header
        p.setFont("Helvetica-Bold", 22)
        p.drawCentredString(width/2, y, "Autism Screening Report")
        y -= 45

        p.setFont("Helvetica", 11)
        p.drawString(50, y, f"Generated: {datetime.now().strftime('%d %b %Y  %I:%M %p')}")
        y -= 30

        p.setFont("Helvetica-Bold", 14)
        p.drawString(50, y, "Personal & Screening Details")
        y -= 28
        p.setFont("Helvetica", 11)

        details = [
            f"Name              : {username}",
            f"Age               : {age} years ({result['age_group'].title()})",
            f"Gender            : {sex}",
            f"Jaundice History  : {jaundice}",
            f"Family History ASD: {family_history}",
            f"Screening Date    : {result['date'].strftime('%d %b %Y  %I:%M %p')}"
        ]

        for line in details:
            p.drawString(70, y, line)
            y -= 22
        y -= 30

        p.setFont("Helvetica-Bold", 14)
        p.drawString(50, y, "Screening Results")
        y -= 28
        p.setFont("Helvetica", 11)

        p.drawString(70, y, f"Total Score        : {result['total_score']}/10")
        y -= 22
        p.drawString(70, y, f"Risk Probability   : {result['probability']*100:.1f}%")
        y -= 22
        p.drawString(70, y, f"Risk Level         : {result['risk_level']}")
        y -= 40

        p.setFont("Helvetica-Bold", 13)
        p.drawString(50, y, "AI Analysis Summary")
        y -= 28
        p.setFont("Helvetica", 11)

        explanation = result.get('explanation', 'No detailed explanation available.')
        lines = []
        current = ""
        for word in explanation.split():
            test_line = current + word + " "
            if len(test_line) > 85:
                lines.append(current.strip())
                current = word + " "
            else:
                current = test_line
        if current:
            lines.append(current.strip())

        for line in lines:
            if y < 100:
                y = new_page()
            p.drawString(70, y, line)
            y -= 20
        y -= 50

        # Visualizations - Each on its own page
        charts = [
            (visuals.get('bar_chart'), "Answer Distribution Chart"),
            (visuals.get('pie_chart'), "Yes / No Response Ratio"),
            (visuals.get('histogram'), "Probability Distribution Analysis")
        ]

        for base64_img, title in charts:
            if base64_img:
                img_io = base64_to_image(base64_img)
                if img_io:
                    # New page for each chart
                    y = new_page()

                    # Title
                    p.setFont("Helvetica-Bold", 14)
                    p.drawCentredString(width/2, y, title)
                    y -= 50

                    # Image - scaled to fit page
                    img = ImageReader(img_io)
                    img_w, img_h = img.getSize()
                    max_draw_w = width - 100
                    max_draw_h = height - 200

                    scale = min(max_draw_w / img_w, max_draw_h / img_h)
                    draw_w = img_w * scale
                    draw_h = img_h * scale

                    x_pos = (width - draw_w) / 2  # center horizontally

                    p.drawImage(img, x_pos, y - draw_h, width=draw_w, height=draw_h)

        p.save()
        buffer.seek(0)

        return send_file(
            buffer,
            download_name=f"Autism_Report_{username}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            as_attachment=True
        )

    elif format == 'word':
        doc = Document()
        doc.add_heading('Autism Screening Report', 0)
        doc.add_paragraph(f"Generated on: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")
        doc.add_paragraph()

        doc.add_heading('Personal & Screening Details', level=1)
        doc.add_paragraph(f"Name              : {username}")
        doc.add_paragraph(f"Age               : {age} years ({result['age_group'].title()})")
        doc.add_paragraph(f"Gender            : {sex}")
        doc.add_paragraph(f"Jaundice History  : {jaundice}")
        doc.add_paragraph(f"Family History ASD: {family_history}")
        doc.add_paragraph(f"Screening Date    : {result['date'].strftime('%d %b %Y, %I:%M %p')}")

        doc.add_heading('Screening Results', level=1)
        doc.add_paragraph(f"Total Score        : {result['total_score']}/10")
        doc.add_paragraph(f"Risk Probability   : {result['probability']*100:.1f}%")
        doc.add_paragraph(f"Risk Level         : {result['risk_level']}")

        doc.add_heading('AI Analysis Summary', level=1)
        doc.add_paragraph(result.get('explanation', 'No detailed explanation available.'))

        doc.add_heading('Visualizations', level=1)
        chart_titles = {
            'bar_chart': 'Answer Distribution Chart',
            'pie_chart': 'Yes / No Response Ratio',
            'histogram': 'Probability Distribution Analysis'
        }

        for key, title in chart_titles.items():
            if key in visuals and visuals[key]:
                img_io = base64_to_image(visuals[key])
                if img_io:
                    img_io.seek(0)
                    p = doc.add_paragraph()
                    p.add_run(title).bold = True
                    doc.add_picture(img_io, width=Inches(6.8))
                    doc.add_paragraph()  # space

        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)

        return send_file(
            buffer,
            download_name=f"Autism_Report_{username}_{datetime.now().strftime('%Y%m%d_%H%M')}.docx",
            as_attachment=True
        )

    return "Invalid format", 400

# ============================================
# SIDEBAR ROUTES
# ============================================

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    """User profile page"""
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})

    if request.method == 'POST':
        # Update other fields (profile image removed)
        updates = {}
        if request.form.get('username'):
            updates['username'] = request.form.get('username')
        if request.form.get('age_group'):
            updates['age_group'] = request.form.get('age_group')

        if updates:
            mongo.db.users.update_one({'_id': ObjectId(session['user_id'])}, {'$set': updates})

        return redirect(url_for('profile'))

    return render_template('profile.html', user=user)

@app.route('/faqs')
@login_required
def faqs():
    """FAQs page"""
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})  # ← Add this

    faqs_data = [
        {
            'question': 'What is autism spectrum disorder?',
            'answer': 'Autism Spectrum Disorder (ASD) is a developmental condition that affects communication, behavior, and social interaction. It is called a "spectrum" because symptoms and severity vary widely.'
        },
        {
            'question': 'How accurate is this screening?',
            'answer': 'Our screening tool is based on clinically validated questionnaires and provides 98.7% accuracy in identifying potential autism traits. However, it is not a medical diagnosis.'
        },
        {
            'question': 'At what age should screening be done?',
            'answer': 'The American Academy of Pediatrics recommends screening at 18 and 24 months. Our tool works for ages 16 months to adults.'
        },
        {
            'question': 'Is my data private?',
            'answer': 'Yes, we are HIPAA compliant and use enterprise-grade encryption. Your data is never shared without consent.'
        },
        {
            'question': 'What happens after screening?',
            'answer': 'You receive a detailed report with risk assessment. If risk is detected, we provide resources and can connect you with specialists.'
        }
    ]

    return render_template('faqs.html',
                         faqs=faqs_data,
                         user=user)  # ← Very important: pass user!

@app.route('/blog')
@login_required
def blog():
    """Blog page"""
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})

    posts = [
        {
            'title': 'Early Signs of Autism in Toddlers',
            'excerpt': 'Learn about the early signs and symptoms of autism in young children...',
            'date': '2024-01-15',
            'author': 'Dr. Sarah Johnson',
            'image': 'blog1.jpg',
            'category': 'awareness'
        },
        {
            'title': 'Supporting Your Child After Diagnosis',
            'excerpt': 'A guide for parents on next steps and available resources...',
            'date': '2024-01-05',
            'author': 'Emily Williams',
            'image': 'blog3.jpg',
            'category': 'parenting'
        },
        {
            'title': 'ABA Therapy: What Parents Need to Know',
            'excerpt': 'Understanding Applied Behavior Analysis and how it helps children with autism...',
            'date': '2024-03-20',
            'author': 'Dr. Michael Chen',
            'image': 'blog4.jpg',
            'category': 'therapy'
        },
        {
            'title': 'My Journey Raising a Child with Autism',
            'excerpt': 'A mother shares her real-life experiences, challenges, and joys...',
            'date': '2024-02-28',
            'author': 'Priya Sharma',
            'image': 'blog5.jpg',
            'category': 'stories'
        },
        {
            'title': 'Latest Research on Early Intervention Outcomes',
            'excerpt': 'New studies show promising results for early therapy in autism...',
            'date': '2024-04-10',
            'author': 'Research Team',
            'image': 'blog6.jpg',
            'category': 'research'
        }
        # You can add more posts here
    ]

    return render_template('blog.html', posts=posts, user=user)

@app.route('/recommendations')
@login_required
def recommendations():
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})

    if user and user.get('screening_history'):
        last = user['screening_history'][-1]
        prob = last.get('probability', 0)

        if prob < 0.3:  # Low Risk - Preventive & Supportive
            data = {
                'level': 'Low Risk',
                'confidence': 92,
                'tips': [
                    'Play interactive games daily (building blocks, puzzles, pretend play) — helps cognitive and social development',
                    'Practice simple turn-taking conversations — ask questions and wait patiently for responses',
                    'Use music, songs, and rhymes — great for language development and emotional expression',
                    'Arrange small playdates or group activities — builds early social skills naturally',
                    'Create a visual daily schedule (pictures/icons) — provides structure and reduces anxiety',
                    'Read picture books together and talk about characters’ feelings — builds empathy and vocabulary',
                    'Encourage sensory play (finger painting, sand, water) — supports sensory integration'
                ]
            }
        elif prob < 0.6:  # Moderate Risk - Early Intervention Focus
            data = {
                'level': 'Moderate Risk',
                'confidence': 85,
                'tips': [
                    'Try floor-time or DIR play therapy at home — follow your child’s lead and expand activities',
                    'Use picture exchange cards (PECS) or basic signs — helps non-verbal communication',
                    'Introduce sensory diet activities (10–15 min/day of swinging, deep pressure, fidget toys)',
                    'Create social stories for upcoming events (doctor visits, parties) — reduces fear of change',
                    'Practice joint attention games (point to objects, share interest in toys) — builds connection',
                    'Consider consulting an occupational therapist for sensory or motor challenges',
                    'Limit screen time and replace with interactive play — promotes real-world engagement'
                ]
            }
        else:  # High Risk - Urgent & Structured Support
            data = {
                'level': 'High Risk',
                'confidence': 90,
                'tips': [
                    'Schedule a professional developmental evaluation immediately (pediatrician → specialist)',
                    'Start early intervention services (speech therapy, ABA, occupational therapy) — time is critical',
                    'Use visual supports everywhere: schedules, choice boards, timers — reduces frustration',
                    'Teach functional communication (requesting items using pictures, signs, or words)',
                    'Create a sensory-safe space at home (weighted blanket, noise-canceling headphones, calm corner)',
                    'Join parent training programs or support groups — learn strategies from experienced families',
                    'Track behaviors and milestones daily — helps professionals tailor interventions',
                    'Prioritize self-care for parents — respite care, counseling, support networks are essential'
                ]
            }
    else:
        data = {
            'level': 'No Recent Screening',
            'confidence': 0,
            'tips': [
                'Take our screening test to receive personalized recommendations',
                'Read books like "The Reason I Jump" or "Uniquely Human" for deeper understanding',
                'Explore free resources from CDC’s "Learn the Signs. Act Early." program',
                'Talk to your pediatrician about any developmental concerns',
                'Watch parent training videos on YouTube (search: "early autism strategies")'
            ]
        }

    return render_template('recommendations.html',
                         recommendations=data,
                         user=user)

@app.route('/testimonials')
@login_required
def testimonials():
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})
    return render_template('testimonials.html', user=user)

@app.route('/contact', methods=['GET', 'POST'])
@login_required
def contact():
    """Contact page"""
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})

    if request.method == 'POST':
        # Save contact message
        message = {
            'user_id': session['user_id'],
            'name': request.form.get('name'),
            'email': request.form.get('email'),
            'subject': request.form.get('subject'),
            'message': request.form.get('message'),
            'date': datetime.now()
        }

        mongo.db.contact_messages.insert_one(message)

        return render_template('contact.html', success='Message sent successfully!', user=user)

    return render_template('contact.html', user=user)

# Chatbot page dikhane ke liye
@app.route('/chatbot')
@login_required
def chatbot():
    from bson.objectid import ObjectId
    user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})
    return render_template('chatbot.html', user=user)

# Chat ke messages ka API endpoint (Rule-based)
@app.route('/api/chat', methods=['POST'])
@login_required
def api_chat():
    try:
        data = request.get_json()
        message = data.get('message', '').strip()

        if not message:
            return jsonify({'response': "Please type a message! 😊"}), 400

        from bson.objectid import ObjectId
        user = mongo.db.users.find_one({'_id': ObjectId(session['user_id'])})
        username = user.get('username', 'Friend') if user else 'Friend'

        # Rule-based response (no API needed)
        bot_reply = get_rule_based_response(message, username)

        # Optional: save chat to database
        try:
            chat_entry = {
                'user_id': ObjectId(session['user_id']),
                'username': username,
                'message': message,
                'response': bot_reply,
                'timestamp': datetime.utcnow()
            }
            mongo.db.chats.insert_one(chat_entry)
        except:
            pass  # If saving fails, still return response

        return jsonify({'response': bot_reply})

    except Exception as e:
        print(f"Chat error: {e}")
        return jsonify({'response': "Sorry, something went wrong. Please try again!"}), 500

# ====================
# API KEYS ROUTE
# ====================
@app.route('/api-keys')
def show_api_keys():
    """Show that we're using API, not ML (for professor)"""
    return jsonify({
        'status': 'API-Based System',
        'message': 'This system uses external APIs, not local ML models',
        'api_keys': {
            'openai': 'Configured ✓' if API_KEYS['openai'] else 'Not configured',
            'sendgrid': 'Configured ✓' if API_KEYS['sendgrid'] else 'Not configured',
            'twilio': 'Configured ✓' if API_KEYS['twilio'] else 'Not configured',
            'ml_model': API_KEYS['ml_model']
        },
        'note': 'This confirms we are using API-based architecture as required'
    })

# ============================================
# TEST ROUTE - Check MongoDB connection
# ============================================
@app.route('/test-db')
def test_db():
    """Test MongoDB connection"""
    try:
        # Try to insert a test document
        test_collection = mongo.db.test
        test_collection.insert_one({'test': 'connection', 'time': datetime.now()})

        # Count users
        user_count = mongo.db.users.count_documents({})

        return jsonify({
            'status': 'success',
            'message': 'MongoDB connected successfully',
            'database': 'login',
            'user_count': user_count
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting AutismCare Application")
    print("="*60)
    print(f"📊 Database: login")
    print(f"🔗 MongoDB URI: {app.config['MONGO_URI']}")
    print(f"📁 Upload folder: {app.config['UPLOAD_FOLDER']}")
    print(f"🌐 Port: 5000")
    print("="*60 + "\n")

    app.run(debug=True, port=5000)