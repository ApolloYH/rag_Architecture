# Copyright (c) OpenMMLab. All rights reserved.
"""LLM server proxy."""
import json
import os
import random
import time
from datetime import datetime, timedelta
import threading
import subprocess
import pytoml
import requests
from aiohttp import web
from loguru import logger
from openai import OpenAI

logger.add('out.log')
def check_gpu_max_memory_gb():
    """
    获取当前机器上可用的最大GPU显存大小，单位为GB。

    Args:
        无。

    Returns:
        float: 当前机器上可用的最大GPU显存大小，单位为GB。
            如果无法获取GPU信息或GPU设备不存在，则返回-1。

    """
    try:
        import torch
        device = torch.device('cuda')
        return torch.cuda.get_device_properties(
            device).total_memory / (  # noqa E501
                1 << 30)
    except Exception as e:
        logger.error(str(e))
    return -1


def build_messages(prompt, history, system: str = None):
    """
    根据给定的prompt、history和system构建消息列表。
    Args:
        prompt (str): 用户输入的prompt。
        history (List[Tuple[str, str]]): 历史对话记录，每个元素为一个元组，表示一次对话，其中第一个元素为用户输入，第二个元素为助手响应。
        system (str, optional): 系统提示信息。默认为None。
    Returns:
        List[Dict[str, str]]: 消息列表，每个元素为一个字典，包含两个键值对：'role'表示消息发送者角色，'content'表示消息内容。
    """
    messages = []
    if system is not None and len(system) > 0:
        messages.append({'role': 'system', 'content': system})
    for item in history:
        messages.append({'role': 'user', 'content': item[0]})
        messages.append({'role': 'assistant', 'content': item[1]})
    messages.append({'role': 'user', 'content': prompt})
    return messages


def os_run(cmd: str):
    ret = os.popen(cmd)
    ret = ret.read().rstrip().lstrip()
    return ret


#控制每分钟速率请求
class RPM:

    def __init__(self, rpm: int = 30):
        self.rpm = rpm
        self.record = {'slot': self.get_minute_slot(), 'counter': 0}

    def get_minute_slot(self):
        current_time = time.time()
        dt_object = datetime.fromtimestamp(current_time)
        total_minutes_since_midnight = dt_object.hour * 60 + dt_object.minute
        return total_minutes_since_midnight

    def wait(self):
        current = time.time()
        dt_object = datetime.fromtimestamp(current)
        minute_slot = self.get_minute_slot()

        if self.record['slot'] == minute_slot:
            # check RPM exceed
            if self.record['counter'] >= self.rpm:
                # wait until next minute
                next_minute = dt_object.replace(
                    second=0, microsecond=0) + timedelta(minutes=1)
                _next = next_minute.timestamp()
                sleep_time = abs(_next - current)
                time.sleep(sleep_time)

                self.record = {'slot': self.get_minute_slot(), 'counter': 0}
        else:
            self.record = {'slot': self.get_minute_slot(), 'counter': 0}
        self.record['counter'] += 1
        logger.debug(self.record)
#配置llm
class HybridLLMServer:
    """A class to handle server-side interactions with a hybrid language
    learning model (LLM) service.

    This class is responsible for initializing the local and remote LLMs,
    generating responses from these models as per the provided configuration,
    and handling retries in case of failures.
    """

    def __init__(self,
                 config_path: str,
                 device: str = 'cuda',
                 retry=2) -> None:
        """Initialize the HybridLLMServer with the given configuration, device,
        and number of retries."""
        with open(config_path, encoding='utf8') as f:
            llm_config = pytoml.load(f)['llm']
            # bind_port = int(llm_config['server']['local_llm_bind_port'])
        self.device = device
        self.retry = retry
        self.llm_config = llm_config
        self.server_config = llm_config['server']
        self.enable_remote = llm_config['enable_remote']
        self.enable_local = llm_config['enable_local']
        self.local_max_length = self.server_config['local_llm_max_text_length']
        self.remote_max_length = self.server_config['remote_llm_max_text_length']
        self.remote_type = self.server_config['remote_type']
        model_path = self.server_config['local_llm_path']

        _rpm = 500
        if 'rpm' in self.server_config:
            _rpm = self.server_config['rpm']
        self.rpm = RPM(_rpm)
        self.token = ('', 0)

        if self.enable_local:
            # 启动一个线程来运行本地 LLM
            if check_gpu_max_memory_gb() < 20:
                logger.warning(
                    'GPU mem < 20GB, try Experience Version or set llm.server.local_llm_path="Qwen/Qwen-7B-Chat-Int8" in `config.ini`'  # noqa E501
                )
            self.local_llm_thread = threading.Thread(target=self.start_local_llm, args=(model_path,))
            self.local_llm_thread.start()
            self.backend_type = "local"
        elif self.enable_remote:
            self.backend_type = "remote"
        else:
            raise ValueError("Either 'enable_local' or 'enable_remote' must be set to True.")

    def start_local_llm(self, model_path: str) -> None:
        """启动本地 LLM 脚本."""
        try:
            subprocess.Popen(['python', model_path], shell=False)
            print(f"Local LLM script {model_path} started successfully.")
        except Exception as e:
            print(f"Failed to start local LLM script: {e}")
            raise
    def call_local(self,
                 prompt,
                 history,
                 use_stream: bool = False,
                 system: str = None):
        """Generate a response from openai API.

        Args:
            prompt (str): The prompt to send to openai API.
            history (list): List of previous interactions.

        Returns:
            str: Generated response from RPC.
        """
        base_url = "http://127.0.0.1:8000/v1/"
        client = OpenAI(api_key="EMPTY", base_url=base_url)
        messages = build_messages(prompt=prompt,
                                  history=history,
                                  system=system)

        logger.debug('remote api sending: {}'.format(messages))
        completion = client.chat.completions.create(
            model="glm-4",
            messages=messages,
            stream=use_stream,
            temperature=0.4,
            presence_penalty=1.2,
            top_p=0.8,
        )
        def stream(completion):
            for chunk in completion:
                yield(chunk.choices[0].delta.content)
        if completion:
            if use_stream:
                return stream(completion)
            else:
                return completion.choices[0].message.content
        # return completion.choices[0].message.content
    def call_puyu(self, prompt, history):
        url = 'https://puyu.openxlab.org.cn/puyu/api/v1/chat/completion'

        now = time.time()
        if int(now - self.token[1]) >= 1800:
            logger.debug('refresh token {}'.format(time.time()))
            self.token = (os_run('openxlab token'), time.time())

        header = {
            'Content-Type': 'application/json',
            'Authorization': self.token[0]
        }

        logger.info('prompt length {}'.format(len(prompt)))
        history = history[-4:]

        messages = []
        for item in history:
            messages.append({'role': 'user', 'content': item[0]})
            messages.append({'role': 'assistant', 'content': item[1]})
        messages.append({'role': 'user', 'content': prompt})

        data = {
            'model': 'internlm2-20b-latest',
            'messages': messages,
            'n': 1,
            'disable_report': False,
            'top_p': 0.9,
            'temperature': 0.8,
            'request_output_len': 2048
        }

        output_text = ''
        self.rpm.wait()

        res_json = requests.post(url,
                                 headers=header,
                                 data=json.dumps(data),
                                 timeout=120).json()
        logger.debug(res_json)

        # fix token
        if 'msgCode' in res_json and res_json['msgCode'] == 'A0202':
            # token error retry
            logger.error('token error, try refresh')
            self.token = (os_run('openxlab token'), time.time())
            header = {
                'Content-Type': 'application/json',
                'Authorization': self.token[0]
            }
            res_json = requests.post(url,
                                     headers=header,
                                     data=json.dumps(data),
                                     timeout=120).json()
            logger.debug(res_json)

        res_data = res_json['data']
        if len(res_data) < 1:
            logger.error('debug:')
            logger.error(res_json)
            return output_text
        output_text = res_data['choices'][0]['text']

        logger.info(res_json)
        if '仩嗨亾笁潪能實験厔' in output_text:
            raise Exception('internlm model waterprint !!!')
        return output_text

    def call_kimi(self, prompt, history):
        """Generate a response from Kimi (a remote LLM).

        Args:
            prompt (str): The prompt to send to Kimi.
            history (list): List of previous interactions.

        Returns:
            str: Generated response from Kimi.
        """
        client = OpenAI(
            api_key=self.server_config['remote_api_key'],
            base_url='https://api.moonshot.cn/v1',
        )

        SYSTEM = '你是 Kimi，由 Moonshot AI 提供的人工智能助手，你更擅长中文和英文的对话。你会为用户提供安全，有帮助，准确的回答。同时，你会拒绝一些涉及恐怖主义，种族歧视，黄色暴力，政治宗教等问题的回答。Moonshot AI 为专有名词，不可翻译成其他语言。'  # noqa E501
        messages = build_messages(prompt=prompt,
                                  history=history,
                                  system=SYSTEM)

        logger.debug('remote api sending: {}'.format(messages))

        model = self.server_config['remote_llm_model']

        if model == 'auto':
            prompt_len = len(prompt)
            if prompt_len <= int(8192 * 1.5) - 1024:
                model = 'moonshot-v1-8k'
            elif prompt_len <= int(32768 * 1.5) - 1024:
                model = 'moonshot-v1-32k'
            else:
                prompt = prompt[0: int(128000 * 1.5) -1024]
                model = 'moonshot-v1-128k'

        logger.info('choose kimi model {}'.format(model))

        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
        )
        return completion.choices[0].message.content

    def call_gpt(self,
                 prompt,
                 history,
                 base_url: str = None,
                 system: str = None):
        """Generate a response from openai API.

        Args:
            prompt (str): The prompt to send to openai API.
            history (list): List of previous interactions.

        Returns:
            str: Generated response from RPC.
        """
        if base_url is not None:
            client = OpenAI(api_key=self.server_config['remote_api_key'],
                            base_url=base_url)
        else:
            client = OpenAI(api_key=self.server_config['remote_api_key'])

        messages = build_messages(prompt=prompt,
                                  history=history,
                                  system=system)

        logger.debug('remote api sending: {}'.format(messages))
        completion = client.chat.completions.create(
            model=self.server_config['remote_llm_model'],
            messages=messages,
            temperature=0.0,
        )
        return completion.choices[0].message.content

    def call_deepseek(self, prompt, history):
        """Generate a response from deepseek (a remote LLM).

        Args:
            prompt (str): The prompt to send.
            history (list): List of previous interactions.

        Returns:
            str: Generated response.
        """
        client = OpenAI(
            api_key=self.server_config['remote_api_key'],
            base_url='https://api.deepseek.com/v1',
        )

        messages = build_messages(
            prompt=prompt,
            history=history,
            system='You are a helpful assistant')  # noqa E501

        logger.debug('remote api sending: {}'.format(messages))
        completion = client.chat.completions.create(
            model=self.server_config['remote_llm_model'],
            messages=messages,
            temperature=0.1,
        )
        return completion.choices[0].message.content

    def call_zhipuai(self, prompt, history):
        """Generate a response from zhipuai (a remote LLM).

        Args:
            prompt (str): The prompt to send.
            history (list): List of previous interactions.

        Returns:
            str: Generated response.
        """
        try:
            from zhipuai import ZhipuAI
            client = ZhipuAI(api_key=self.server_config['remote_api_key'])
        except Exception as e:
            logger.error(str(e))
            logger.error('please `pip install zhipuai` and check API_KEY')
            return ''

        messages = build_messages(
            prompt=prompt,
            history=history,
            system='You are a helpful assistant')  # noqa E501

        logger.debug('remote api sending: {}'.format(messages))
        completion = client.chat.completions.create(
            model=self.server_config['remote_llm_model'],
            messages=messages,
            temperature=0.1,
        )
        return completion.choices[0].message.content

    def call_alles_apin(self, prompt: str, history: list):
        self.rpm.wait()

        url = 'https://openxlab.org.cn/gw/alles-apin-hub/v1/openai/v2/text/chat'
        headers = {
            'content-type': 'application/json',
            'alles-apin-token': self.server_config['remote_api_key']
        }

        messages = build_messages(prompt=prompt, history=history)

        payload = {
            'model': 'gpt-4-1106-preview',
            'messages': messages,
            'temperature': 0.1
        }
        text = ''
        response = requests.post(url,
                                 headers=headers,
                                 data=json.dumps(payload))

        logger.debug(response.text)
        resp_json = response.json()
        if resp_json['msgCode'] == '10000':
            data = resp_json['data']
            if len(data['choices']) > 0:
                text = data['choices'][0]['message']['content']

        return text

    def generate_response(self, prompt, history=[], backend=str):
        """
        根据配置从相应的大型语言模型（LLM）生成响应。如果失败，则使用指数退避策略。

        Args:
            prompt (str): 发送给LLM的提示。
            history (list, optional): 之前的交互列表。默认为空列表。
            backend (str): 要调用的LLM类型。支持'local'、'remote'和指定的LLM名称（如'kimi'、'deepseek'等）。

        Returns:
            tuple: 由LLM生成的响应和错误消息组成的元组。
        """
        output_text = ''
        error = ''
        time_tokenizer = time.time()

        # if backend == 'local' and self.inference is None:
        #     logger.error(
        #         "!!! fatal error.  !!! \n Detect `enable_local=0` in `config.ini` while backend='local', please immediately stop the service and check it. \n For this request, autofix the backend to '{}' and proceed."
        #         .format(self.server_config['remote_type']))
        #     backend = self.server_config['remote_type']

        if self.backend_type == 'remote':
            # not specify remote LLM type, use config
            backend = self.server_config['remote_type']
            print("启动成功")

        if self.backend_type == 'local':
                prompt = prompt[0:self.local_max_length]
                output_text = self.call_local(prompt=prompt,
                                                history=history)

        else:
            prompt = prompt[0:self.remote_max_length]

            life = 0
            while life < self.retry:

                try:
                    if backend == 'kimi':
                        output_text = self.call_kimi(prompt=prompt,
                                                     history=history)
                    elif backend == 'deepseek':
                        output_text = self.call_deepseek(prompt=prompt,
                                                         history=history)
                    elif backend == 'zhipuai':
                        output_text = self.call_zhipuai(prompt=prompt,
                                                        history=history)

                    elif backend == 'xi-api' or backend == 'gpt':
                        base_url = None
                        system = None
                        if backend == 'xi-api':
                            base_url = 'https://api.xi-ai.cn/v1'
                            system = 'You are a helpful assistant.'
                        output_text = self.call_gpt(prompt=prompt,
                                                    history=history,
                                                    base_url=base_url,
                                                    system=system)

                    elif backend == 'puyu':
                        output_text = self.call_puyu(prompt=prompt,
                                                     history=history)

                    elif backend == 'alles-apin':
                        output_text = self.call_alles_apin(prompt=prompt,
                                                           history=history)
                    else:
                        error = 'unknown backend {}'.format(backend)
                        logger.error(error)

                    # skip retry
                    break

                except Exception as e:
                    # exponential backoff
                    error = str(e)
                    logger.error(error)

                    if 'Error code: 401' in error or 'invalid api_key' in error:
                        break

                    life += 1
                    randval = random.randint(1, int(pow(2, life)))
                    time.sleep(randval)

                    if backend == 'puyu':
                        # for puyu API, refresh token
                        self.token = (os_run('openxlab token'), time.time())

        logger.info((prompt, output_text))
        time_finish = time.time()

        logger.debug('Q:{} A:{} \t\t backend {} timecost {} '.format(
            prompt[-100:-1], output_text, backend,
            time_finish - time_tokenizer))
        return output_text, error


