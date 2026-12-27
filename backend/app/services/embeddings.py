import threading

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ..config import (
    EMBEDDING_MODEL,
    EMBEDDING_NORMALIZE,
)
from ..vector_store import store_documents


class _HuggingFaceOnnxModel:
    def __init__(self, model_name: str) -> None:
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(
            repo_id=model_name,
            filename="onnx/model_quint8_avx2.onnx",
        )
        tokenizer_path = hf_hub_download(
            repo_id=model_name,
            filename="tokenizer.json",
        )

        self._np = np
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_truncation(max_length=256)

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session_options.inter_op_num_threads = 1
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._session = ort.InferenceSession(
            model_path,
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        if not {"input_ids", "attention_mask"}.issubset(self._input_names):
            raise ValueError(f"Unsupported ONNX inputs for embedding model {model_name}")

    def embed(self, text: str) -> list[float]:
        np = self._np
        encoding = self._tokenizer.encode(text)
        inputs = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
            "token_type_ids": np.asarray([encoding.type_ids], dtype=np.int64),
        }
        outputs = self._session.run(
            None,
            {name: inputs[name] for name in self._input_names},
        )[0]

        mask = inputs["attention_mask"].astype(np.float32)[..., None]
        vector = (outputs * mask).sum(axis=1) / mask.sum(axis=1)
        if EMBEDDING_NORMALIZE:
            vector /= np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-12)
        return vector[0].tolist()


class LazyHuggingFaceEmbeddings(Embeddings):
    def __init__(self) -> None:
        self._model: _HuggingFaceOnnxModel | None = None
        self._model_lock = threading.Lock()

    def _get_model(self) -> _HuggingFaceOnnxModel:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = _HuggingFaceOnnxModel(EMBEDDING_MODEL)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._get_model()
        return [model.embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._get_model().embed(text)


embedding_model = LazyHuggingFaceEmbeddings()


def create_embedding(docs: list[Document]):
    """Embed and persist documents using the configured vector store."""
    return store_documents(docs, embedding_function=embedding_model)