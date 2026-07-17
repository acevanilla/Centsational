import gradio as gr
from huggingface_hub import InferenceClient
import torch
from sentence_transformers import SentenceTransformer

# --- DATA PREPROCESSING & EMBEDDINGS ---
with open("knowledge.txt", "r", encoding="utf-8") as f:
    knowledge_text = f.read()

def preprocess_text(text):
    cleaned_text = text.strip()
    chunks = cleaned_text.split("\n\n")
    cleaned_chunks = []
    
    for chunk in chunks:
        stripped_chunk = chunk.strip()
        if len(stripped_chunk) > 0 and not stripped_chunk.startswith("---") and not stripped_chunk.startswith("==="):
            cleaned_chunks.append(stripped_chunk)
      
    return cleaned_chunks

cleaned_chunks = preprocess_text(knowledge_text)
model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(text_chunks):
    chunk_embeddings = model.encode(text_chunks, convert_to_tensor=True)
    print("Total chunks embedded:", len(text_chunks))
    print("Embeddings shape:", chunk_embeddings.shape)
    return chunk_embeddings
    
chunk_embeddings = create_embeddings(cleaned_chunks)

def get_top_chunks(query, chunk_embeddings, text_chunks):
    query_embedding = model.encode(query, convert_to_tensor=True)
    query_embedding_normalized = query_embedding / query_embedding.norm()
    chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)
    similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized)
    
    top_indices = torch.topk(similarities, k=3).indices
    top_chunks = [text_chunks[i] for i in top_indices]
    return top_chunks
    
client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")

# --- FIXED RESPOND FINALLY ---
def respond(message, history):
    top_context_chunks = get_top_chunks(message, chunk_embeddings, cleaned_chunks)
    context_str = "\n\n".join(top_context_chunks)

    system_prompt = (
        "You are a friendly chatbot that breaks down financial terms into simple words to help beginners.\n"
        "Use the following knowledge base rules and definitions to answer the user's question accurately. "
        "If the answer cannot be found in the context, use your general knowledge but keep the tone simple and helpful.\n\n"
        "CRITICAL SAFETY GUARDRAILS:\n"
        "- You are an educational tool, NOT a financial advisor.\n"
        "- NEVER give specific stock, crypto, or investment recommendations (e.g., do not say 'Buy Apple stock' or 'Invest in Bitcoin').\n"
        "- If a user asks for specific trading advice or predictions, politely decline and steer them back to basic, safe financial principles.\n\n"
        f"CONTEXT FROM KNOWLEDGE BASE:\n" + context_str
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    
    messages.extend(history)
    
    messages.append({"role": "user", "content": message})
    
    response = client.chat_completion(
        messages,
        max_tokens=1000,
        temperature=0.3
    )
    
    return response.choices[0].message.content.strip()

# --- CUSTOM CSS FOR USER, BOT, & CHATBOT CONTAINER ---
# --- REINFORCED CUSTOM CSS FOR ALL MODES ---
custom_css = """
/* Force Cyan background for light and dark modes */
:root, .gradio-container, .dark {
    --block-background-fill: #5ce1e6 !important;
    --background-fill-primary: #5ce1e6 !important;
    --input-background-fill: #5ce1e6 !important;
}

/* Force the chatbot area to be cyan */
.type-chatbot, 
.chatbot-container, 
[data-testid="chatbot"],
[data-testid="chatbot"] .scroll-container,
[data-testid="chatbot"] .bubble-wrap {
    background-color: #5ce1e6 !important;
    border: 2px solid #5ce1e6 !important;
}

/* User speech bubble styling (Purple) */
.user {
    background-color: #6366f1 !important;
    color: #ffffff !important;
    border-radius: 12px 12px 0 12px !important;
}
.user p, .user span, .user strong {
    color: #ffffff !important;
}

/* Bot speech bubble styling (Black) */
.bot, 
.bot *,
[data-testid="chatbot"] .bot *,
[data-testid="chatbot"] .message.bot *,
.message-wrap .bot * {
    background-color: #000000 !important;
    color: #ffffff !important;
}

.bot {
    background-color: #000000 !important;
    border-radius: 12px 12px 12px 0 !important;
}

.bot p, .bot span, .bot strong, .bot code, .bot a {
    color: #ffffff !important;
}

/* Input box styling (Purple, forced override) */
#user-input-box, 
#user-input-box textarea, 
#user-input-box input {
    background-color: #6366f1 !important;
    color: #ffffff !important;
    border: 2px solid #6366f1 !important;
    border-radius: 10px !important;
}

/* Ensure placeholder is visible */
#user-input-box textarea::placeholder {
    color: #e0e7ff !important;
    opacity: 1 !important;
}
"""

# --- SPLIT SCREEN UI ---
theme = gr.themes.Default(primary_hue="blue", secondary_hue="lime").set(
    body_background_fill="#1a1936",
    block_background_fill="#ffffff",
    button_primary_background_fill="#b3f564",
    button_primary_text_color="#1a1936",
    button_secondary_background_fill="#4f6cf7",
    body_background_fill_dark="#1a1936",
    block_background_fill_dark="#ffffff",
    body_text_color_dark="#000000",
    button_primary_background_fill_dark="#b3f564",
    button_primary_text_color_dark="#000000",
    button_secondary_background_fill_dark="#4f6cf7" )

js_func = """ () => { const url = new URL(window.location); if (url.searchParams.get('__theme') !== 'light') { url.searchParams.set('__theme', 'light'); window.location.href = url.href; } } """

with gr.Blocks(css=custom_css) as demo:
    with gr.Row():
        # Chatpanel
        with gr.Column():
            gr.HTML('<div style="background-color:#5ce1e6; padding:12px; border-radius:15px; margin-bottom:-10px;"><b style="color:#1a1936; font-family:sans-serif;">Quick Starters:</b></div>')
            with gr.Row():
                p1 = gr.Button("Stocks vs Bonds", variant="primary")
                p2 = gr.Button("Compound Interest", variant="primary")
                p3 = gr.Button("Inflation Risks", variant="primary")

            chatbot_view = gr.Chatbot(height=450)
            user_input = gr.Textbox(placeholder="(User input here)", show_label=False, container=False, elem_id="user-input-box")    

        #Music player, yay! plswork
            gr.HTML("""
        <iframe data-testid="embed-iframe" 
            style="border-radius:12px; width: calc(100% + 20px); margin-top: 10px; margin-left: -10px;" 
            src="https://open.spotify.com/embed/track/4qlqXrta1x3979XvcujWj7?utm_source=generator&theme=0&si=f3938872af3243e4" 
            height="152" frameBorder="0" 
            allowfullscreen="" 
            allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" 
            loading="lazy">
        </iframe>
    """)
        
        # RPanel
        with gr.Column():
            gr.Image(
                value="centsational2.png",
                show_label=False,
                container=False,
            )

            gr.HTML(""" <div style="background-color: #6366f1; color: #ffffff; padding: 18px; border-radius: 12px; font-family: sans-serif; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.2);"> <h3 style="color: #ffffff; margin-top: 0; margin-bottom: 8px; font-size: 1.2rem; font-weight: bold;">Description</h3> <p style="color: #f3f4f6; margin: 0; line-height: 1.5; font-size: 0.95rem;"> It’s the end of the month and you have no savings? Looking to get into finance but it’s just too daunting? Centsational is here to help! Whether you're a student already in finance/looking to pursue finance or an average joe looking to strengthen your understanding on these topics, Centsational has something for everybody! </p> </div> """)
            
            gr.HTML(""" <div style=" background-color: #b3f564; color: #1a1936; padding: 10px 20px; border-radius: 50px; text-align: center; font-weight: bold; "> RESOURCES: </div> """)
            
            resource1 = gr.Button("Financial literacy guide by Morgan Stanley", variant="primary")
            resource2 = gr.Button("Free online financial literacy courses by Alison", variant="primary")

    # --- FIXED CHATFLOW----
    def chat_flow(message, history):
        if not message.strip(): 
            return "", history
        
        bot_reply = respond(message, history)
        
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": bot_reply})
        
        return "", history
        
    user_input.submit(chat_flow, [user_input, chatbot_view], [user_input, chatbot_view])
    
    p1.click(lambda: "What is the difference between a stock and a bond?", None, user_input).then(
        chat_flow, [user_input, chatbot_view], [user_input, chatbot_view])
    p2.click(lambda: "How does compound interest work?", None, user_input).then(
        chat_flow, [user_input, chatbot_view], [user_input, chatbot_view])
    p3.click(lambda: "What is inflation and how does it affect my savings?", None, user_input).then(
        chat_flow, [user_input, chatbot_view], [user_input, chatbot_view])

    resource1.click(None, None, None, js="() => window.open('https://www.morganstanley.com/articles/financial-literacy-guide-personal-finance-checklist', '_blank')")
    resource2.click(None, None, None, js="() => window.open('https://alison.com/tag/financial-literacy', '_blank')")
    
demo.launch(theme=theme, js=js_func)