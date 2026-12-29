import os
from flask import Flask, jsonify, render_template_string, request
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

app = Flask(__name__)

# 1. تحميل النموذج الخفيف تلقائياً
print("جاري تحميل النموذج...")
model_path = hf_hub_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    filename="qwen2.5-0.5b-instruct-q2_k.gguf",
    local_dir="./models",
)

# 2. تشغيل النموذج في الذاكرة
llm = Llama(model_path=model_path, n_ctx=1024, n_threads=2, verbose=False)

# واجهة الويب المدمجة (تحتوي على خانة إدخال وزر للرد)
HTML_PAGE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>مساعد الذكاء الاصطناعي</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f4f9; display: flex; justify-content: center; padding: 20px; }
        .chat-box { width: 100%; max-width: 500px; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        textarea { width: 100%; height: 80px; padding: 10px; border-radius: 5px; border: 1px solid #ccc; box-sizing: border-box; font-size: 16px; }
        button { width: 100%; padding: 12px; margin-top: 10px; background: #007bff; color: white; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; }
        button:disabled { background: #999; }
        .reply { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 5px; white-space: pre-wrap; min-height: 40px; }
    </style>
</head>
<body>
    <div class="chat-box">
        <h3>اسأل النموذج المحلي (Qwen 0.5B)</h3>
        <textarea id="prompt" placeholder="اكتب رسالتك هنا..."></textarea>
        <button id="sendBtn" onclick="sendMessage()">إرسال والرد</button>
        <div class="reply" id="replyBox">الرد هيظهر هنا...</div>
    </div>

    <script>
        async function sendMessage() {
            const promptText = document.getElementById("prompt").value.trim();
            if (!promptText) return;

            const btn = document.getElementById("sendBtn");
            const replyBox = document.getElementById("replyBox");

            btn.disabled = true;
            btn.innerText = "جاري التفكير والرد...";
            replyBox.innerText = "...";

            try {
                const response = await fetch("/v1/chat/completions", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        messages: [
                            { role: "system", content: "أنت مساعد ذكي تتحدث العربية باختصار ووضوح." },
                            { role: "user", content: promptText }
                        ],
                        max_tokens: 256
                    })
                });
                const data = await response.json();
                replyBox.innerText = data.choices[0].message.content;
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


# الصفحة الرئيسية بالواجهة والزر
@app.route("/", methods=["GET"])
def home():
  return render_template_string(HTML_PAGE)


# مسار الـ API للردود (يخدم الواجهة وأي تطبيق خارجي)
@app.route("/v1/chat/completions", methods=["POST"])
def chat():
  data = request.json
  messages = data.get("messages", [])
  max_tokens = data.get("max_tokens", 256)
  temperature = data.get("temperature", 0.7)

  response = llm.create_chat_completion(
      messages=messages, max_tokens=max_tokens, temperature=temperature
  )
  return jsonify(response)


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 8000))
  app.run(host="0.0.0.0", port=port)
