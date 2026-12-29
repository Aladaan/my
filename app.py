import json
import os
import threading
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context
from llama_cpp import Llama
import requests

app = Flask(__name__)

API_SECRET = os.environ.get("API_SECRET", "my-secret-123")
model_lock = threading.Lock()

# 1. نموذج Llama 3.2 1B مضغوط Q3_K_M (حجمه ~550 ميجا فقط - خفيف وسريع جداً)
# 1. نموذج Llama 3.2 1B مضغوط Q3_K_L (موجود رسمياً وحجمه ~600 ميجا فقط)
MODEL_PATH = "Llama-3.2-1B-Instruct-Q3_K_L.gguf"
base = "https://huggingface.co"
repo = "/bartowski/Llama-3.2-1B-Instruct-GGUF"
file_path = "/resolve/main/Llama-3.2-1B-Instruct-Q3_K_L.gguf"
MODEL_URL = base + repo + file_path

# حذف أي ملفات نماذج قديمة لتفريغ الرامات والهارد
for f_name in os.listdir("."):
  if f_name.endswith(".gguf") and f_name != MODEL_PATH:
    os.remove(f_name)

if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) < 550_000_000:
  os.remove(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
  print("جاري تحميل النموذج الخفيف Llama 3.2 1B...")
  with requests.get(MODEL_URL, stream=True, allow_redirects=True) as r:
    r.raise_for_status()
    with open(MODEL_PATH, "wb") as f:
      for chunk in r.iter_content(chunk_size=1024 * 1024):
        if chunk:
          f.write(chunk)
  print("تم التحميل بنجاح!")

# 2. تشغيل بأخف إعدادات ممكنة على المعالج والرامات
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=256,  # ذاكرة صغيرة لسرعة فائقة وتوفير الرام
    n_batch=256,  # معالجة سريعة للسؤال
    n_threads=1,  # نواة صافية بدون تشتيت
    verbose=False,
)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>مساعد الذكاء الاصطناعي الخفيف</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f4f9; display: flex; justify-content: center; padding: 20px; }
        .chat-box { width: 100%; max-width: 600px; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        textarea { width: 100%; height: 80px; padding: 10px; border-radius: 5px; border: 1px solid #ccc; box-sizing: border-box; font-size: 16px; }
        input { width: 100%; padding: 10px; margin-bottom: 10px; border-radius: 5px; border: 1px solid #ccc; box-sizing: border-box; }
        button { width: 100%; padding: 12px; margin-top: 10px; background: #28a745; color: white; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; font-weight: bold; }
        button:disabled { background: #999; }
        .reply { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 5px; white-space: pre-wrap; min-height: 50px; line-height: 1.6; }
    </style>
</head>
<body>
    <div class="chat-box">
        <h3>اختبار السيرفر الخفيف (Llama 3.2 1B)</h3>
        <input type="password" id="apiKey" value="my-secret-123">
        <textarea id="prompt" placeholder="اكتب سؤالك باختصار..."></textarea>
        <button id="sendBtn" onclick="sendMessage()">إرسال والرد</button>
        <div class="reply" id="replyBox">الرد هيظهر هنا بسرعة...</div>
    </div>

    <script>
        async function sendMessage() {
            const promptText = document.getElementById("prompt").value.trim();
            const apiKey = document.getElementById("apiKey").value.trim();
            if (!promptText) return;

            const btn = document.getElementById("sendBtn");
            const replyBox = document.getElementById("replyBox");

            btn.disabled = true;
            btn.innerText = "جاري الرد...";
            replyBox.innerText = "";

            try {
                const response = await fetch("/v1/chat/completions", {
                    method: "POST",
                    headers: { 
                        "Content-Type": "application/json",
                        "Authorization": "Bearer " + apiKey
                    },
                    body: JSON.stringify({
                        messages: [
                            { role: "system", content: "أجب بالعربية الفصحى باختصار شديد في سطرين فقط." },
                            { role: "user", content: promptText }
                        ],
                        max_tokens: 120,
                        temperature: 0.3,
                        stream: true
                    })
                });

                const reader = response.body.getReader();
                const decoder = new TextDecoder("utf-8");

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    const chunk = decoder.decode(value, { stream: true });
                    const lines = chunk.split("\\n");
                    for (const line of lines) {
                        if (line.startsWith("data: ") && line !== "data: [DONE]") {
                            try {
                                const data = JSON.parse(line.slice(6));
                                const token = data.choices[0].delta.content || "";
                                replyBox.innerText += token;
                            } catch (e) {}
                        }
                    }
                }
            } catch (err) {
                replyBox.innerText = "حصل خطأ في الاتصال بالسيرفر.";
            } finally {
                btn.disabled = false;
                btn.innerText = "إرسال والرد";
            }
        }
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET"])
def home():
  return render_template_string(HTML_PAGE)

@app.route("/v1/chat/completions", methods=["POST"])
def chat():
  auth = request.headers.get("Authorization", "")
  if auth != f"Bearer {API_SECRET}":
    return jsonify({"error": "غير مصرح بالوصول"}), 401

  data = request.json
  messages = data.get("messages", [])
  max_tokens = min(data.get("max_tokens", 120), 150)  # سقف خفيف لسرعة الرد
  temperature = data.get("temperature", 0.3)
  stream = data.get("stream", False)

  if stream:

    def generate():
      with model_lock:
        response = llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=True,
        )
        for chunk in response:
          yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(generate()), mimetype="text/event-stream"
    )

  with model_lock:
    response = llm.create_chat_completion(
        messages=messages, max_tokens=max_tokens, temperature=temperature
    )
  return jsonify(response)

if __name__ == "__main__":
  port = int(os.environ.get("PORT", 8000))
  app.run(host="0.0.0.0", port=port)
