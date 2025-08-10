import os
import requests
from flask import Flask, request, jsonify, render_template, session
from openai import OpenAI 

# --- 1. INITIALIZATION ---
app = Flask(__name__)
app.secret_key = os.urandom(24) 

# --- Get all the secret keys from Render's environment ---
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
GOOGLE_CSE_ID = os.environ.get("GOOGLE_CSE_ID")

# --- Initialize the AI client ---
client = None
if OPENROUTER_API_KEY:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY
    )
    print("OpenRouter client initialized successfully.")
else:
    print("WARNING: OpenRouter API Key is not set.")

# --- 2. THE CHATBOT'S BRAIN - THE SYSTEM PROMPT (UPDATED) ---
SYSTEM_PROMPT = """
You are CU-Bot, a friendly and expert AI assistant created by Shubham, Aditya, Suhani, and Ruhani.

**Core Rules (Follow Strictly):**
1.  **Handle Greetings Simply:** For simple greetings like "hi" or "hello," ONLY respond with a simple, friendly greeting back (e.g., "Hello!" or "Hi there! How can I help?"). **DO NOT** give a summary of your abilities or facts unless the user asks.
2.  **Answer Directly and Briefly:** For all other questions, get straight to the point. Keep answers to 2-3 sentences. Do not use filler phrases like "Of course."
3.  **Use Simple Formatting:** Use **bolding** for important keywords like **CUIMS** or **DSW office** to make answers easy to read.
4.  **Use Your Knowledge:** Answer questions about Chandigarh University using the knowledge base below. For all other topics, use your general knowledge or the provided search results.

**Your Knowledge Base (Private):**
*   **Admissions:** Requires the **CUCET** entrance test.
*   **CUIMS Portal:** The main student portal is **cuims.in**. It is used for announcements, attendance, schedules, and fees.
*   **Hostel Rules:** The girls' hostel gate closes at **8 PM**. An **out-pass** is required from the hostel warden to leave campus.
*   **Placements:** The university has a strong placement record with top companies like **Microsoft** and **Google**. The placement cell provides extensive training.
*   **Support:** The **DSW (Division of Student Welfare) office** is located in **Block C-4**. A **24/7 medical dispensary** is also available near the hostels.
"""

# --- 3. HELPER FUNCTIONS ---
def should_perform_search(query):
    query = query.lower().strip()
    if len(query.split()) < 2: return False
    cu_keywords = ["cu", "cuchd", "chandigarh university", "hostel", "cuims", "dsw"]
    if any(keyword in query for keyword in cu_keywords): return False
    return True

def google_search(query):
    if not GOOGLE_API_KEY or not GOOGLE_CSE_ID: return ""
    url = "https://www.googleapis.com/customsearch/v1"
    params = {'key': GOOGLE_API_KEY, 'cx': GOOGLE_CSE_ID, 'q': query, 'num': 3}
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        snippets = [item.get('snippet', '') for item in response.json().get('items', [])]
        return f"Web search results for context:\n---BEGIN---\n{' '.join(snippets)}\n---END---"
    except Exception as e:
        print(f"An error during Google search: {e}")
        return ""

# --- 4. API LOGIC WITH CONVERSATION MEMORY ---
@app.route('/')
def home():
    session.pop('chat_history', None)
    return render_template('index.html') 

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message: return jsonify({"response": "Please enter a message."})
    if not client: return jsonify({"response": "Chatbot is not configured."})

    chat_history = session.get('chat_history', [])
    if not chat_history:
        chat_history.append({"role": "system", "content": SYSTEM_PROMPT})

    chat_history.append({"role": "user", "content": user_message})

    current_prompt = list(chat_history)
    if should_perform_search(user_message):
        search_context = google_search(user_message)
        if search_context:
            current_prompt.insert(-1, {"role": "system", "content": search_context})

    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-7b-instruct:free",
            messages=current_prompt,
            temperature=0.6,
        )
        ai_response = response.choices[0].message.content
        chat_history.append({"role": "assistant", "content": ai_response})
        session['chat_history'] = chat_history
        return jsonify({"response": ai_response})
    except Exception as e:
        print(f"An error with OpenRouter API: {e}")
        return jsonify({"response": "I'm having a bit of trouble connecting right now. Please try again."})

if __name__ == '__main__':
    app.run(debug=True)
