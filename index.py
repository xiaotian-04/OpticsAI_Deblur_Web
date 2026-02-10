# api/index.py（Vercel适配版）
from flask import Flask, request, jsonify, render_template, send_file
import cv2
import numpy as np
import requests
import os
import io

# 初始化Flask app（Vercel必须用这个方式）
app = Flask(__name__, template_folder="../templates")

# 【唯一需要改的地方】替换成你的硅基流动API Key
API_KEY = "sk-nkrfxxmcdhhpczgtojjpsinlvmcrzvmuxkbcnqrytwjgzjcw"

# ========== AI问答接口 ==========
@app.route('/api/ask', methods=['POST'])
def ask():
    data = request.get_json()
    q = data.get('q', '')
    url = "https://api.siliconflow.cn/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }
    payload = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": q}]
    }
    try:
        res = requests.post(url, json=payload, headers=headers)
        answer = res.json()['choices'][0]['message']['content']
        return jsonify({"answer": answer})
    except Exception as e:
        return jsonify({"answer": f"出错了：{str(e)}"})

# ========== 图像去模糊接口（适配Vercel） ==========
@app.route('/api/deblur', methods=['POST'])
def deblur():
    file = request.files.get('image')
    if not file:
        return jsonify({"error": "请上传图片"})
    # 读取图片
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    # 去模糊处理
    deblur_img = cv2.GaussianBlur(img, (0,0), 1.5)
    # Vercel适配：用BytesIO返回图片
    img_byte_arr = io.BytesIO()
    cv2.imencode('.jpg', deblur_img)[1].tofile(img_byte_arr)
    img_byte_arr.seek(0)
    return send_file(img_byte_arr, mimetype='image/jpeg')

# ========== 主页 ==========
@app.route('/')
def index():
    return render_template('index.html')

# ========== Vercel Serverless入口（必须有） ==========
def handler(environ, start_response):
    return app(environ, start_response)
