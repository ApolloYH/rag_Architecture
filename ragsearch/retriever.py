# Copyright (c) OpenMMLab. All rights reserved.
"""extract feature and search with user query."""
import os
import time

import numpy as np
import pytoml
from BCEmbedding import RerankerModel
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS as Vectorstore
from langchain_community.vectorstores.utils import DistanceStrategy
from loguru import logger
from sklearn.metrics import precision_recall_curve

import json
import os
import pytoml
import jieba
from langchain_core.documents import Document
import hashlib

class BM25FaissSearch:
    def __init__(self, config_path,is_picture=False):
        """
        初始化函数，用于创建一个检索器对象。

        Args:
            path (str, optional): FAISS索引文件持久化的路径，默认为'faiss_name'。
            top_k (int, optional): 返回的相似度最高的k个结果，默认为5。
        """
        with open(config_path, encoding='utf8') as f:
            config = pytoml.load(f)['feature_store']
            BM25_data_path = config['BM25_data_path']
            faiss_name = config['work_dir']
            top_k = config['top_k']

        self.top_k = top_k
        self.faiss_name = faiss_name
        self.BM25_data_path = BM25_data_path
        self.is_picture = is_picture
        self.retriever = self._get_BM25_retriever(top_k)
   
        
        
        # load_dataset(data_path)
    def _bm25_search(self, real_query):
        """
        调用BM25检索器
        """
        
        docs = self.retriever.invoke(real_query)
        retrieval_results = []
        if not self.is_picture:
            for doc in docs:
                retrieval_results.append(
                    {"content": doc.metadata["answer"]}
                )
        else:
            for doc in docs:
                retrieval_results.append(
                    {"content": doc.page_content}
                )
            # score -= 
            # score -= 1
            # 将文档的内容、评分和标题添加到结果列表中
        return retrieval_results

    def search(self, query, **kwargs):
        """
        执行检索
        """
        real_query = query
        return self._bm25_search(real_query)
    def _load_dataset(self):
        """
        加载数据集文件
        """
        json_data = []
        if not os.path.exists(self.BM25_data_path):
            return logger.error("数据集路径不存在")
        if self.is_picture:
            json_data_path = os.path.join(self.BM25_data_path, "response_json_output.json")
        else:
            json_data_path = os.path.join(self.BM25_data_path,"text_data.json" )
        with open(json_data_path, 'r', encoding='utf-8') as f:
            json_data.extend(json.load(f))
        return json_data


    def _tokenize_chinese(self,text):
        """
        使用jieba进行中文分词
        """
        # 我也不知道为什么，直接把jieba.lcut作为BM25Retriever.from_defaults的参数，会导致无法pickle序列化
        # 这里重新封装一下，就可以了
        return jieba.lcut(text)


    def _create_BM25_retriever(self,top_k=10):
        """
        基于待编码文档集，创建BM25检索器，分词器使用jieba
        """
        from langchain_community.retrievers import BM25Retriever
        docs = self._generate_docs()
        bm25_retriever = BM25Retriever.from_documents(documents=docs, preprocess_func=self._tokenize_chinese)
        bm25_retriever.k = top_k
        return bm25_retriever


    def _get_BM25_retriever(self,top_k=10):
        """
        获取BM25检索器，如果已经存在则加载，否则创建并持久化
        """
        import pickle
        suffix = "/bm25retriever_picture.pkl" if self.is_picture else "/bm25retriever.pkl"
        retriever_path = self.faiss_name + suffix

        if os.path.exists(retriever_path):
            bm25_retriever = pickle.load(open(retriever_path, 'rb'))
            bm25_retriever.k = top_k
        else:
            bm25_retriever = self._create_BM25_retriever(top_k)
            pickle.dump(bm25_retriever, open(retriever_path, 'wb'))

        return bm25_retriever
    def _generate_docs(self,json_data=None):
        """
        将原始数据转换为适用于问答对编码的langchain Document对象
        """
        if json_data is None:
            json_data = self._load_dataset()

        # 创建待编码文档集
        docs = []
        for i in range(len(json_data)):
            if not self.is_picture:
                # 处理普通文本问答对
                content = json_data[i]['question']
                metadata = {"answer": json_data[i]['question']+json_data[i]['answer']}
            else:
                # 处理图片相关的问答对
                content = json_data[i]['title'] + "," + json_data[i]['content']
                metadata = {"answer": json_data[i]['title']}
            
            docs.append(Document(page_content=content, metadata=metadata))

        return docs



class Retriever:
    """Tokenize and extract features from the project's documents, for use in
    the reject pipeline and response pipeline."""

    def __init__(self, embeddings, reranker, work_dir: str,
                 reject_throttle: float,bm25search,is_picture=False) -> None:
        """Init with model device type and config."""
        self.reject_throttle = reject_throttle
        self.bm25search = bm25search
        self.reranker = reranker
        self.is_picture = is_picture
        # 根据is_picture值设置路径前缀
        db_prefix = 'picture_' if is_picture else ''

        # 加载rejecter Vectorstore
        self.rejecter = Vectorstore.load_local(
            os.path.join(work_dir, f'{db_prefix}db_reject'),
            embeddings=embeddings,
            allow_dangerous_deserialization=True)

        # 加载retriever Vectorstore
        self.retriever = Vectorstore.load_local(
            os.path.join(work_dir, f'{db_prefix}db_response'),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT)

                    
    def is_reject(self, question, k=30, disable_throttle=False):
        """If no search results below the threshold can be found from the
        database, reject this query."""
        if disable_throttle:
            # for searching throttle during update sample
            docs_with_score = self.rejecter.similarity_search_with_relevance_scores(
                question, k=1)
            if len(docs_with_score) < 1:
                return True, docs_with_score
            return False, docs_with_score
        else:
            docs_with_score = self.rejecter.similarity_search_with_relevance_scores(
                question, k=k)
            ret = []
            max_score = -1
            top1 = None
            for (doc, score) in docs_with_score:
                if score >= self.reject_throttle:
                    ret.append(doc)
                if score > max_score:
                    max_score = score
                    top1 = (doc, score)
            reject = False if len(ret) > 0 else True
            return reject, [top1]

    #更新问答阈值
    def update_throttle(self,
                        config_path: str = 'config.ini',
                        good_questions=[],
                        bad_questions=[]
                        ):
        """Update reject throttle based on positive and negative examples."""

        if len(good_questions) == 0 or len(bad_questions) == 0:
            raise Exception('good and bad question examples cat not be empty.')
        questions = good_questions + bad_questions
        predictions = []
        for question in questions:
            self.reject_throttle = -1
            _, docs = self.is_reject(question=question, disable_throttle=True)
            score = docs[0][1]
            predictions.append(max(0, score))

        labels = [1 for _ in range(len(good_questions))
                  ] + [0 for _ in range(len(bad_questions))]
        precision, recall, thresholds = precision_recall_curve(
            labels, predictions)
        sum_precision_recall = precision[:-1] + recall[:-1]
        index_max = np.argmax(sum_precision_recall)
        optimal_threshold = max(thresholds[index_max], 0.0)
        with open(config_path, encoding='utf8') as f:
            config = pytoml.load(f)

        if not self.is_picture:
            config['feature_store']['reject_throttle'] = float(optimal_threshold)
            throttle_type = 'reject_throttle'
        else:
            config['feature_store']['picture_reject_throttle'] = float(optimal_threshold)
            throttle_type = 'picture_reject_throttle'

        with open(config_path, 'w', encoding='utf8') as f:
            pytoml.dump(config, f)

        logger.info(
            f'The optimal threshold is: {optimal_threshold}, saved it to {config_path} as {throttle_type}'  # noqa E501
        )

    def get_content_hash(self,content):
    # 生成文档内容的哈希值
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def query(self,
              question: str,
              context_max_length: int = 16000):
        """
        对问题进行处理，并从向量存储数据库中返回最佳匹配项。
        如果问题被拒绝，则返回None。

        Args:
            question (str): 用户提出的问题。
            context_max_length (int, optional): 上下文最大长度。默认为16000。
        Returns:
            tuple[bool, List[Dict]]: 包含两个元素的元组，分别为:
                - bool: 是否成功匹配到结果，True表示成功，False表示失败。
                - List[Dict]: 最佳匹配项的列表，每个元素为字典类型，包含以下内容：

        """
        if question is None or len(question) < 1:
            return None, [{"source": 'none'}]

        if len(question) > 512:
            logger.warning('input too long, truncate to 512')
            question = question[0:512]

        reject, docs = self.is_reject(question=question)
        assert (len(docs) > 0)
        if reject:
            return None, [docs[0][0].metadata]

        faissdocs = self.retriever.search(query=question,search_type="mmr")
        bm25docs = self.bm25search.search(question)
        docs = []
        seen_hashes = set()
        for i in range(len(faissdocs)):
            docs.append(faissdocs[i].page_content)
            content_hash = self.get_content_hash(faissdocs[i].page_content)
            seen_hashes.add(content_hash)
        for i in range(len(bm25docs)):
            if self.get_content_hash(bm25docs[i]["content"]) not in seen_hashes:
                docs.append(bm25docs[i]["content"])

        rerankdocs = self.reranker.rerank(question, docs)
        return True, [rerankdocs]
    
#配置检索器
class CacheRetriever:

    def __init__(self, config_path: str, max_len: int = 4):
        self.cache = dict()
        self.max_len = max_len
        self.config_path = config_path
        with open(config_path, "r",encoding='utf-8') as f:
            config = pytoml.load(f)['feature_store']
            self.embedding_model_path = config['embedding_model_path']
            self.reranker_model_path = config['reranker_model_path']
            self.reject_throttle = config['reject_throttle']
            self.work_dir = config['work_dir']
            self.picture_reject_throttle = config['picture_reject_throttle']

        # load text2vec and rerank model
        logger.info('loading test2vec and rerank models')
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_path,
            # model_kwargs={'device': 'cuda'},
            encode_kwargs={
                'batch_size': 32,
                'normalize_embeddings': True
            })

        model = RerankerModel(model_name_or_path=self.reranker_model_path)
        self.reranker = model
#实例化得到检索器，如果is_picture为True，则使用图片检索
#如果is_picture为False，则使用文本检索
#最大缓存实例对象为四个
    def get(self,
            fs_id="default" ,is_picture=False):
        # print(self.work_dir,self.config_path)
        if fs_id in self.cache:
            self.cache[fs_id]['time'] = time.time()
            return self.cache[fs_id]['retriever']

        if not os.path.exists(self.work_dir) or not os.path.exists(self.config_path):
            return None, 'workdir or config.ini not exist'
        if is_picture:
            self.reject_throttle = self.picture_reject_throttle
        if len(self.cache) >= self.max_len:
            # drop the oldest one
            del_key = None
            min_time = time.time()
            for key, value in self.cache.items():
                cur_time = value['time']
                if cur_time < min_time:
                    min_time = cur_time
                    del_key = key

            if del_key is not None:
                del_value = self.cache[del_key]
                self.cache.pop(del_key)
                del del_value['retriever']
        
        retriever = Retriever(embeddings=self.embeddings,
                              reranker=self.reranker,
                              work_dir=self.work_dir,
                              reject_throttle=self.reject_throttle,
                              bm25search = BM25FaissSearch(self.config_path,is_picture),
                              is_picture=is_picture)
        self.cache[fs_id] = {'retriever': retriever, 'time': time.time()}
        return retriever

    def pop(self, fs_id: str):
        if fs_id not in self.cache:
            return
        del_value = self.cache[fs_id]
        self.cache.pop(fs_id)
        del del_value
