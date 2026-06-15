from modelscope.hub.snapshot_download import snapshot_download

local_dir = r"D:\cache\modelscope\hub\models\rerank"

snapshot_download(
    # 北京人工智能研究院（BAAI） 发布的大尺寸 BGE 重排序模型，专为文本相关性排序设计，精度较高
    model_id="BAAI/bge-reranker-large",
    cache_dir=local_dir,
)

print("下载完成，模型目录：", local_dir)
