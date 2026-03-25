import os,json
from ragsearch.retriever import CacheRetriever
from ragsearch.feature_store import FeatureStore
from ragsearch.file_operation import FileOperation
import argparse,pytoml

import pickle
from ragsearch.llm_servers import HybridLLMServer
from flask import Flask, request, jsonify,session,render_template,send_from_directory
from concurrent.futures import ThreadPoolExecutor
from flask_cors import CORS

with open("config.ini", encoding='utf8') as f:
    config = pytoml.load(f)['feature_store']
    resource  =  config["resource"]
    repo_dir = config["repodir"]
    work_dir = config["work_dir"]
    is_init = config["is_init"]
    new_id_text_mapping = config["new_id_text_mapping"]
def init_(config_path):
    cache = CacheRetriever(config_path=config_path)
    fs_init = FeatureStore(embeddings=cache.embeddings,
                    reranker=cache.reranker,
                    config_path=config_path,
                    is_picture=True)

    #初始化picture
    fs_init.picture_initialize()
    a = cache.get(fs_id="1",is_picture=True)
    with open(os.path.join(resource,"bad_picture_question.json"),"r",encoding="utf-8") as f:
        bad_questions = json.load(f)
    with open(os.path.join(resource,"good_picture_question.json"),"r",encoding="utf-8") as f:
        good_questions = json.load(f)
    a.update_throttle(config_path=config_path,
                                good_questions=good_questions,
                                bad_questions=bad_questions)
    cache.pop("1")
    del a,fs_init


    #初始化文本
    fs_init = FeatureStore(embeddings=cache.embeddings,
                    reranker=cache.reranker,
                    config_path=config_path)
    file_opr = FileOperation()
    files = file_opr.scan_dir(repo_dir=repo_dir)
    fs_init.initialize(files=files, work_dir=work_dir)
    file_opr.summarize(files)
    del fs_init

    a = cache.get(fs_id="2",is_picture=False)
    with open(os.path.join(resource, 'good_question.json'),encoding="utf-8") as f:
        good_questions = json.load(f)
    with open(os.path.join(resource, 'bad_question.json'),encoding="utf-8") as f:
        bad_questions = json.load(f)
    a.update_throttle(config_path=config_path,
                                good_questions=good_questions,
                                bad_questions=bad_questions)

    cache.pop("2")
    del a
if __name__ == '__main__' and is_init:
    init_(config_path=r"config.ini")
def Configuration(config_path):
    cache = CacheRetriever(config_path=config_path)
    picture_retriver = cache.get(fs_id="picture",is_picture=True)
    with open(new_id_text_mapping,"rb") as f:
            docstore = pickle.load(f)
    llm = HybridLLMServer(config_path=config_path)
    text_retriver = cache.get(fs_id="text",is_picture=False)
    return picture_retriver,text_retriver,docstore,llm
def make_dir(path):
    os.makedirs(path, exist_ok=True)
    return os.path.abspath(path)
picture_retriver,text_retriver,docstore,llm=Configuration(config_path="config.ini")

EXTRACT_PROMPT = '''
### prompt
请你判断问题是否与整个建筑行业有关包括但不限于结构，暖通，给排水，电气，建筑这些方面。\n\n如果相关，你需要从问题中抽取关键词，去除无意义的词，然后将其重新组合成一句话,\n\n如果无关直接输出用户输入的query,不要回答其他内容。
###示例
##用户输入：在会展建筑照明标准值是什么，会议室、洽谈室、宴会厅的值分别是多少
##输出：会展建筑照明标准值，会议室、洽谈室、宴会厅照明标准值分别是多少
### 问题：
```
{query}
```
'''
PROMPT =  '''
### Role
建筑领域专家

## Skills
- 专业的建筑知识和技术背景
- 能够准确判断和应用建筑资料
- 出色的分析和回答能力

## Action
根据用户问题和提供的资料，提供专业的建筑领域解答，包括资料引用和合理推断。\n\n
如果用户问题与建筑无关，作为百科专家提供回答
## Format
- 根据资料相关性，分条精简地回答问题
- 如无相关资料，使用专业知识进行合理解答
- 回答时，尽量避免冗长，直击要点
- 分点回答，每一句话都单独一行，使用md格式
## Constraints
- 引用资料时需确保其与问题高度相关，不相关的部分请忽略
- 如资料为空或无关，应以百科专家的身份，根据自身广泛知识进行解答
- 不要被历史记录影响，历史记录只是你参考资料的一部分，不是用户的问题。
## 
资料: 
```
{material}
```
用户问题:
```
{query}
```
'''
JUDGMENT_PROMPT='''
请你判断问题是否与整个建筑行业有关包括但不限于结构，暖通，给排水，电气，建筑这些方面。\n\n如果相关返回True\n\n\n如果不相关返回False
\n\n
```
{query}
```
\n\n
'''
app = Flask(__name__)
CORS(app) 
app.config['UPLOAD_FOLDER'] = os.path.join(work_dir, "Picture")
chat_history = []
# picture_path_base=make_dir(os.path.join(work_dir,"Picture"))

def generate_history(question: str, response: str):
    global chat_history
    if question is None or len(question) < 1:
        return chat_history
    try:
        result = question
        answer = response
        # 将问题和回答附加到聊天历史中
        chat_history.append((result, answer))
        # 保持聊天历史的长度不超过5
        if len(chat_history) > 5:
            chat_history.pop(0)
        return chat_history
    except Exception as e:
        return e, chat_history
def retrieve_text(query):
    # 假设 text_retriver.query 是一个耗时操作
    return text_retriver.query(query)

def retrieve_pictures(query):
    # 假设 picture_retriver.query 是一个耗时操作
    return picture_retriver.query(query)
@app.route('/index')
def index():
    return render_template('index.html')
# 定义问答API端点
@app.route('/ask', methods=['POST'])
def ask():
    data = request.json
    query = data.get("question", "")
    is_reject,ll = llm.generate_response(prompt=JUDGMENT_PROMPT.format(query=query), history=[])
    if "False" in is_reject:
        is_reject_1 = False
    else:
        is_reject_1 = True
    print(f"*************************************{is_reject}*************************************")
    if is_reject_1:
        print("**************************************执行搜索*********************************")
        picture_query,reponse_1 =  llm.generate_response(prompt=EXTRACT_PROMPT.format(query=query), history=[])
        print(reponse_1,picture_query)
        if not reponse_1:
            print("********************启动信息概括搜索*****************************")
            with ThreadPoolExecutor() as executor:
                # 同时启动文本和图片检索任务
                text_future = executor.submit(retrieve_text, query)
                picture_future = executor.submit(retrieve_pictures, picture_query)
                
                # 获取异步任务的结果
                _,text_result = text_future.result()
                n,m = picture_future.result()
        else:
            with ThreadPoolExecutor() as executor:
                # 同时启动文本和图片检索任务
                text_future = executor.submit(retrieve_text, query)
                picture_future = executor.submit(retrieve_pictures, query)
                
                # 获取异步任务的结果
                _,text_result = text_future.result()
                n,m = picture_future.result()
    else:
        _=False
    picture=[]
    picture_path = []
    if _:
        if n:
            rerank_passages = m[0].get("rerank_passages", [])
            num_passages = min(5, len(rerank_passages))  # 确保不越界
            
            for i in range(num_passages):
                picture.append(rerank_passages[i])
            
            for i in range(len(picture)):
                key = picture[i]
                if key in docstore:
                    picture_path.append(f"image_{docstore[key]}.png")
                elif key.replace("表格和公式,","") in docstore:
                    key = key.replace("表格和公式,","")
                    picture_path.append(f"image_{docstore[key]}.png")
                else:   
                    print(f"Warning: Key {key} not found in docstore")
        docs=[]
        item=0
        for i in text_result[0]["rerank_passages"]:
            item+=len(i)
            if item<4000:
                docs.append(i)
        response, _ = llm.generate_response(PROMPT.format(material=docs, query=query), chat_history)
    else:
        response, _ = llm.generate_response(PROMPT.format(material="", query=query), chat_history)
    if not response:
        response = "很抱歉，我无法回答您的问题。请提供更多信息。"
    with open("question_answer.txt","a") as f:
        print("******************************写入成功********************************")
        f.write(query+"\n"+response+"\n\n")
        f.close()
    # generate_history(session_id, question=query, response=response)
    generate_history(question=query, response=response)
    print(picture_path)
    print(chat_history)
    return jsonify({"response": response,"image_paths": picture_path})
@app.route('/images/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# 启动Flask应用
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
