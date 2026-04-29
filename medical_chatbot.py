import streamlit as st
import pandas as pd
import re
import os
import string
import warnings
import nltk
import requests
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import NotFittedError

# --------------- LLM Configuration ---------------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

try:
    batchit = set(stopwords.words('english'))
    nltk.data.find('corpora/wordnet.zip')
except LookupError:
    st.error("NLTK data missing! Please run the following from your terminal:")
    st.code("python -m nltk.downloader stopwords wordnet")
    st.stop()

lemmatizer = WordNetLemmatizer()

def safsafai(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.split()
    cleaned_words = []
    for word in words:
        if word not in batchit:
            cleaned_words.append(lemmatizer.lemmatize(word))
    text = ' '.join(cleaned_words)
    text = ' '.join(text.split())
    return text

@st.cache_resource
def take():
    try:
        medi = pd.read_csv('medical_data.csv', encoding='latin1')
    except FileNotFoundError:
        st.error("Error: 'medical_data.csv' not found.")
        st.stop()

    medi = medi.fillna('unknown')
    look = medi.copy()
    look['medical_condition_lookup'] = look['medical_condition'].str.lower().str.strip()

    symp = {}
    for index, row in look.iterrows():
        disease_name = row['medical_condition_lookup']
        symptoms_str = str(row['symptoms']).lower()
        cleaned_symptoms_str = safsafai(symptoms_str)
        symptoms_list = [s.strip() for s in cleaned_symptoms_str.split() if s.strip()]
        symptoms_list_from_comma = [s.strip() for s in symptoms_str.split(',') if s.strip()]
        
        unique_symptoms = set(symptoms_list)
        
        for s_comma in symptoms_list_from_comma:
             unique_symptoms.update(safsafai(s_comma).split())

        if disease_name not in symp:
            symp[disease_name] = set()
        symp[disease_name].update(unique_symptoms)

    for disease_name in symp:
        symp[disease_name] = list(symp[disease_name])

    targ = medi['medical_condition']
    feature = medi[['symptoms', 'age_group', 'gender', 'body_part']]
    diagclean = Pipeline(steps=[
        ('cleaner', FunctionTransformer(lambda x: x.apply(safsafai))),
        ('vectorizer', TfidfVectorizer(ngram_range=(1, 2)))
    ])
    cat_transformer = OneHotEncoder(handle_unknown='ignore')

    addition = ColumnTransformer(
        transformers=[
            ('text', diagclean, 'symptoms'),
            ('categorical', cat_transformer, ['age_group', 'gender', 'body_part'])
        ],
        remainder='passthrough'
    )
    diseasebrain = Pipeline(steps=[
        ('preprocessor', addition),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    diseasebrain.fit(feature, targ)

    dict_data = {
        'greet': ["hello", "hi", "hey there", "good morning", "what's up?", "yo", "doctor?"],
        'diagnose': ["I have a headache and fever", "I feel sick", "My symptoms are cough and sore throat", 
                     "feeling unwell", "What could be wrong?", "got a runny nose", "i have oily skin", 
                     "can you tell me what i have?", "i have headache", "i have head ache", 
                     "i have joint pain", "headache and jointpain", "my stomach hurts", "stomachache"],
        'get_prevention': ["how to prevent flu", "prevent malaria", "avoid getting sick", "prevention tips for cold", "how can I stay healthy?"],
        'get_treatment': ["what is the treatment for acne", "how to treat flu", "medication for malaria", "cure for diabetes", "treatment options", "what's the prescription?"],
        'find_location': ["find hospital near me", "where is the closest clinic", "nearby healthpost", "locate a doctor", "emergency room location"],
        'thankyou': ["thanks", "thank you", "okay thanks doc", "appreciate it", "ok", "okay"],
        'goodbye': ["bye", "goodbye", "see you later", "later", "thanks bye"],
        'affirm': ["yes", "y", "indeed", "correct", "confirm", "i do", "yeah"],
        'deny': ["no", "n", "never", "i don't", "nope", "not really"],
        'general_question': [
            "what is the capital of India", "tell me a joke", "who is the president",
            "what is AI", "explain gravity", "how does the internet work",
            "what is machine learning", "tell me about python programming",
            "what is the weather like", "who invented electricity",
            "what is photosynthesis", "define biology",
            "how far is the moon", "what year was India independent",
            "who wrote hamlet", "what is quantum physics",
            "explain blockchain", "what is cryptocurrency",
            "how do vaccines work", "what causes earthquakes"
        ]
    }
    dict1 = []
    dict2 = []
    for intent, examples in dict_data.items():
        for example in examples:
            dict1.append(example)
            dict2.append(intent)
    pipe = Pipeline([
        ('vectorizer', TfidfVectorizer(ngram_range=(1, 2))),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe.fit(dict1, dict2)

    disease = look['medical_condition_lookup'].unique()

    return diseasebrain, pipe, look, disease, symp

diseasebrain, pipe, look, disease, symp = take()

def get_disease_facts(disease_name, df):
    """Extract all available facts about a disease from the dataset as a dict."""
    disease_name_clean = disease_name.lower().strip()
    match = df[df['medical_condition_lookup'] == disease_name_clean]
    if match.empty:
        return None
    row = match.iloc[0]
    facts = {"Condition": disease_name}
    col_map = {
        'symptoms': 'Symptoms', 'drug_name': 'Drug', 'side_effects': 'Side Effects',
        'rx_otc': 'Prescription Type', 'age_group': 'Typical Age Group',
        'gender': 'Gender', 'body_part': 'Affected Body Part',
        'prevention': 'Prevention', 'rating': 'Drug Rating',
    }
    for col, label in col_map.items():
        if col in df.columns:
            val = str(row.get(col, '')).strip()
            if val and val.lower() != 'unknown':
                facts[label] = val
    return facts

def smart_respond(user_query, disease_name, df):
    """Get dataset facts and let LLM write a natural response."""
    facts = get_disease_facts(disease_name, df)
    if not facts:
        return f"I don't have data on '{disease_name}' in my database."
    return ask_llm_with_context(user_query, facts)

def recep(message, known_diseases):
    message_lower = message.lower()
    found_diseases = [d for d in known_diseases if d in message_lower]
    if found_diseases:
        return max(found_diseases, key=len)
    return None

# --------------- LLM Functions ---------------
def _call_ollama(full_prompt):
    """Low-level Ollama call. Returns answer string or None."""
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": full_prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        answer = str(resp.json().get("response", "")).strip()
        return answer if answer else None
    except Exception:
        return None

SYSTEM_PROMPT = (
    "You are Dr. Jhatka, a friendly, warm, and knowledgeable AI medical assistant. "
    "Speak naturally like a real doctor having a conversation. "
    "Use simple language. Keep answers 3-5 sentences. "
    "If the topic is medical, always remind the user to consult a real doctor."
)

def ask_llm(prompt_text):
    """General question → LLM."""
    return _call_ollama(f"{SYSTEM_PROMPT}\n\nUser: {prompt_text}\nDr. Jhatka:")

def ask_llm_with_context(user_query, facts_dict):
    """RAG-style: feed dataset facts to LLM so it writes a natural response."""
    facts_block = "\n".join(f"- {k}: {v}" for k, v in facts_dict.items() if v and str(v) != 'unknown')
    rag_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"You have the following VERIFIED medical data from your database:\n{facts_block}\n\n"
        f"Using ONLY the data above, answer the patient's question naturally and conversationally. "
        f"Do not invent facts beyond what is provided. Always add a disclaimer to see a real doctor.\n\n"
        f"Patient: {user_query}\nDr. Jhatka:"
    )
    answer = _call_ollama(rag_prompt)
    if answer:
        return answer
    # If LLM is down, build a decent template fallback
    parts = [f"Based on the data I have about **{facts_dict.get('Condition', 'this condition')}**:"]
    if facts_dict.get("Drug"): parts.append(f"- A common treatment involves **{facts_dict['Drug']}**.")
    if facts_dict.get("Side Effects"): parts.append(f"- Possible side effects: {facts_dict['Side Effects']}.")
    if facts_dict.get("Symptoms"): parts.append(f"- Common symptoms: {facts_dict['Symptoms']}.")
    if facts_dict.get("Prevention"): parts.append(f"- Prevention: {facts_dict['Prevention']}.")
    parts.append("\n⚠️ **Please consult a qualified doctor for proper diagnosis and treatment.**")
    return "\n".join(parts)

# --------------- Streamlit UI ---------------
st.set_page_config(page_title="Dr.Jhatka ", page_icon="🩺")

st.markdown("""
    <style> .stChatMessage { border-radius: 20px; } </style>
""", unsafe_allow_html=True)

st.title("Chat with Dr.Jhatka 🩺")

# Show LLM status in the sidebar
with st.sidebar:
    st.header("⚙️ LLM Status")
    st.info(f"🖥️ Ollama: **{OLLAMA_MODEL}**")
    st.caption(f"Endpoint: `{OLLAMA_URL}`")
    st.markdown("---")
    st.caption(
        "Make sure Ollama is running locally.\n\n"
        "`ollama serve` → then `ollama pull mistral`"
    )

st.caption("AI Medical Assistant | **Disclaimer:** I am an AI and Mere response galat v hosakte hein. Always consult a qualified healthcare professional.")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm Dr. Jhatka, your AI assistant. Mein aap ki kish tarha madat karsakta huh? Please remember the disclaimer above."}
    ]
if "context" not in st.session_state:
    st.session_state.context = {"state": None, "disease": None}

for message in st.session_state.messages:
    avatar_icon = "🧑‍⚕️" if message["role"] == "assistant" else None
    with st.chat_message(message["role"], avatar=avatar_icon):
        st.markdown(message["content"])

if prompt := st.chat_input("Describe your symptoms or ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    INTENT_THRESHOLD = 0.2 
    
    intent_probabilities = pipe.predict_proba([prompt])[0]
    max_probability = intent_probabilities.max()
    
    if max_probability < INTENT_THRESHOLD:
        daraz = 'unknown' 
    else:
        daraz_index = intent_probabilities.argmax()
        daraz = pipe.classes_[daraz_index]

    response = None  # Will be set by intent handlers or LLM fallback
    current_state = st.session_state.context.get("state")

    if current_state == "awaiting_symptom_confirm":
        if daraz == 'affirm':
            confirmed_disease = st.session_state.context["disease"]
            with st.chat_message("assistant", avatar="🧑‍⚕️"):
                with st.spinner("🔍 Analyzing..."):
                    response = smart_respond(
                        f"The patient confirmed they have {confirmed_disease}. Give them treatment info.",
                        confirmed_disease, look
                    )
                st.markdown(response)
            st.session_state.context = {"state": None, "disease": None}
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.stop()
        elif daraz == 'deny':
            response = "No worries! Could you describe your symptoms in more detail? The more you share, the better I can help. And of course, a real doctor visit is always a good idea."
            st.session_state.context = {"state": None, "disease": None}
        elif daraz == 'diagnose':
            st.session_state.context = {"state": None, "disease": None}
            # Fall through to the diagnose handler below
        else:
            response = "I need a yes or no to continue. Do those additional symptoms apply to you?"

    if current_state == "awaiting_location":
        response = f"Thanks for sharing: {prompt}. Unfortunately, facility lookup isn't available yet. I'd recommend searching Google Maps for hospitals or clinics near {prompt}."
        st.session_state.context = {"state": None, "disease": None}

    elif current_state == "awaiting_more_symptoms":
        original_symptoms = st.session_state.context.get("original_symptoms", "")
        combined_symptoms = original_symptoms + " " + prompt
        register = pd.DataFrame({'symptoms': [combined_symptoms], 'age_group': ['unknown'], 'gender': ['unknown'], 'body_part': ['unknown']})
        try:
            probabilities = diseasebrain.predict_proba(register)[0]
            confidence = probabilities.max()
            if confidence < 0.18:
                response = "Even with those additional details, I'm not confident enough to suggest a specific condition. I'd really recommend seeing a doctor who can examine you properly."
                st.session_state.context = {"state": None, "disease": None}
            else:
                doctor = diseasebrain.classes_[probabilities.argmax()]
                disease_lookup_name = doctor.lower().strip()
                user_symptoms = set(safsafai(combined_symptoms).split())
                other_symptoms = []
                if disease_lookup_name in symp:
                    other_symptoms = list(set(symp[disease_lookup_name]) - user_symptoms)[:3]
                if other_symptoms:
                    symptoms_to_ask = ", ".join(other_symptoms)
                    response = (
                        f"With the additional info, this looks like it could be **{doctor}** "
                        f"(confidence: {confidence*100:.0f}%). "
                        f"Do you also experience any of these: **{symptoms_to_ask}**? (Yes/No)"
                    )
                    st.session_state.context = {"state": "awaiting_symptom_confirm", "disease": doctor}
                else:
                    with st.chat_message("assistant", avatar="🧑‍⚕️"):
                        with st.spinner("🔍 Looking up treatment info..."):
                            response = smart_respond(combined_symptoms, doctor, look)
                        st.markdown(response)
                    st.session_state.context = {"state": None, "disease": None}
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.stop()
        except Exception as e:
            response = f"Something went wrong during analysis: {e}. Please try again."
            st.session_state.context = {"state": None, "disease": None}

    elif daraz == 'diagnose' and response is None:
        st.session_state.context = {"state": None, "disease": None}
        register = pd.DataFrame({'symptoms': [prompt], 'age_group': ['unknown'], 'gender': ['unknown'], 'body_part': ['unknown']})
        try:
            probabilities = diseasebrain.predict_proba(register)[0]
            confidence = probabilities.max()
            if confidence < 0.25:
                response = (
                    f"I'm not fully sure yet (confidence: {confidence*100:.0f}%). "
                    f"Could you tell me more about what you're feeling? Any other symptoms like pain, fever, fatigue?"
                )
                st.session_state.context = {"state": "awaiting_more_symptoms", "original_symptoms": prompt}
            else:
                doctor = diseasebrain.classes_[probabilities.argmax()]
                disease_lookup_name = doctor.lower().strip()
                user_symptoms = set(safsafai(prompt).split())
                other_symptoms = []
                if disease_lookup_name in symp:
                    other_symptoms = list(set(symp[disease_lookup_name]) - user_symptoms)[:3]
                if other_symptoms:
                    symptoms_to_ask = ", ".join(other_symptoms)
                    response = (
                        f"From what you've described, this could be **{doctor}** "
                        f"(confidence: {confidence*100:.0f}%). "
                        f"Do you also experience: **{symptoms_to_ask}**? (Yes/No)"
                    )
                    st.session_state.context = {"state": "awaiting_symptom_confirm", "disease": doctor}
                else:
                    with st.chat_message("assistant", avatar="🧑‍⚕️"):
                        with st.spinner("🔍 Looking up treatment info..."):
                            response = smart_respond(prompt, doctor, look)
                        st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    st.stop()
        except Exception as e:
            response = f"Something went wrong during analysis: {e}. Please try again."

    elif daraz == 'greet' and response is None:
        response = ask_llm(f"The patient just greeted you with: '{prompt}'. Greet them back warmly as Dr. Jhatka and ask how you can help.") or "Hello! I'm Dr. Jhatka. How can I help you today?"

    elif daraz == 'get_treatment' and response is None:
        extracted_disease_name = recep(prompt, disease)
        if extracted_disease_name:
            with st.chat_message("assistant", avatar="🧑‍⚕️"):
                with st.spinner("🔍 Looking up treatment info..."):
                    response = smart_respond(prompt, extracted_disease_name, look)
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.stop()
        else:
            response = "I'd be happy to help with treatment info! Which condition or disease are you asking about?"

    elif daraz == 'get_prevention' and response is None:
        extracted_disease_name = recep(prompt, disease)
        if extracted_disease_name:
            with st.chat_message("assistant", avatar="🧑‍⚕️"):
                with st.spinner("🔍 Looking up prevention tips..."):
                    response = smart_respond(prompt, extracted_disease_name, look)
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.stop()
        else:
            response = "Sure, I can share prevention tips. Which condition are you interested in?"

    elif daraz == 'find_location' and response is None:
        response = "I'd love to help find nearby facilities! Could you share your city or area? (Note: this feature is still being developed.)"
        st.session_state.context = {"state": "awaiting_location", "disease": None}

    elif daraz == 'thankyou' and response is None:
        response = ask_llm(f"The patient said: '{prompt}'. Thank them warmly as Dr. Jhatka.") or "You're very welcome! Take care of yourself. 😊"

    elif daraz == 'goodbye' and response is None:
        response = ask_llm(f"The patient is saying goodbye: '{prompt}'. Say goodbye warmly as Dr. Jhatka.") or "Goodbye! Stay healthy and don't hesitate to come back if you need anything."

    # General / unknown → send to LLM directly
    if response is None:
        with st.chat_message("assistant", avatar="🧑‍⚕️"):
            with st.spinner("🤔 Thinking..."):
                llm_answer = ask_llm(prompt)
            response = llm_answer or "I'm sorry, I couldn't process that right now. Please make sure Ollama is running and try again."
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.stop()

    with st.chat_message("assistant", avatar="🧑‍⚕️"):
        st.markdown(response)
    st.session_state.messages.append({"role": "assistant", "content": response})