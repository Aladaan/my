import json
import os
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context
from llama_cpp import Llama
import requests

app = Flask(__name__)

# 1. إعدادات نموذج 1.5B المضغوط
MODEL_PATH = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
base = "https://huggingface.co"
repo = "/Qwen/Qwen2.5-0.5B-Instruct-GGUF"
file_path = "/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_URL = base + repo + file_path


for old_file in os.listdir("."):
  if old_file.endswith(".gguf") and old_file != MODEL_PATH:
    os.remove(old_file)

if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) < 700_000_000:
  os.remove(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
  print("جاري تحميل النموذج...")
  with requests.get(MODEL_URL, stream=True, allow_redirects=True) as r:
    r.raise_for_status()
    with open(MODEL_PATH, "wb") as f:
      for chunk in r.iter_content(chunk_size=1024 * 1024):
        if chunk:
          f.write(chunk)
  print("تم تحميل النموذج بنجاح!")

# 2. تشغيل النموذج بأقصى سرعة للمعالج الضعيف
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=512,  # تقليل الذاكرة لتسريع الحسابات
    n_threads=2,  # ضبط الأنوية لتجنب بطء التبديل
    n_threads_batch=2,  # تسريع قراءة السؤال نفسه
    flash_attn=True,  # تسريع الانتباه وتقليل استهلاك الرام
    verbose=False,
)

# واجهة الويب المدمجة مع دعم الكتابة المباشرة (Streaming)
HTML_PAGE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>مساعد الذكاء الاصطناعي السريع</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f4f9; display: flex; justify-content: center; padding: 20px; }
        .chat-box { width: 100%; max-width: 600px; background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        textarea { width: 100%; height: 80px; padding: 10px; border-radius: 5px; border: 1px solid #ccc; box-sizing: border-box; font-size: 16px; }
        button { width: 100%; padding: 12px; margin-top: 10px; background: #007bff; color: white; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; font-weight: bold; }
        button:disabled { background: #999; }
        .reply { margin-top: 20px; padding: 15px; background: #e9ecef; border-radius: 5px; white-space: pre-wrap; min-height: 50px; line-height: 1.6; }
    </style>
</head>
<body>
    <div class="chat-box">
        <h3>مساعد الذكاء الاصطناعي المحلي (وضع السرعة)</h3>
        <textarea id="prompt" placeholder="اكتب سؤالك باختصار هنا..."></textarea>
        <button id="sendBtn" onclick="sendMessage()">إرسال والرد</button>
        <div class="reply" id="replyBox">الرد هيظهر هنا كلمة بكلمة...</div>
    </div>

    <script>
        async function sendMessage() {
            const promptText = document.getElementById("prompt").value.trim();
            if (!promptText) return;

            const btn = document.getElementById("sendBtn");
            const replyBox = document.getElementById("replyBox");

            btn.disabled = true;
            btn.innerText = "جاري الرد...";
            replyBox.innerText = "";

            try {
                const response = await fetch("/v1/chat/completions", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        messages: [
                            { role: "system", content: "أنت مساعد ذكي، أجب بالعربية باختصار شديد ومباشر." },
                            { role: "user", content: promptText }
                        ],
                        max_tokens: 200,
                        temperature: 0.5,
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
  data = request.json
  messages = data.get("messages", [])
  max_tokens = data.get("max_tokens", 200)
  temperature = data.get("temperature", 0.5)
  stream = data.get("stream", False)

  if stream:

    def generate():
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

  response = llm.create_chat_completion(
      messages=messages, max_tokens=max_tokens, temperature=temperature
  )
  return jsonify(response)

if __name__ == "__main__":
  port = int(os.environ.get("PORT", 8000))
  app.run(host="0.0.0.0", port=port)
