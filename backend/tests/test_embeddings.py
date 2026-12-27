from unittest.mock import Mock, call

from app.services.embeddings import LazyHuggingFaceEmbeddings, _HuggingFaceOnnxModel


def test_hugging_face_model_loads_only_once_on_first_embedding(monkeypatch):
    model = Mock(spec=_HuggingFaceOnnxModel)
    model.embed.side_effect = [[0.1, 0.2], [0.3, 0.4]]
    model_factory = Mock(return_value=model)
    monkeypatch.setattr(
        "app.services.embeddings._HuggingFaceOnnxModel",
        model_factory,
    )

    embeddings = LazyHuggingFaceEmbeddings()

    model_factory.assert_not_called()
    assert embeddings.embed_documents(["document"]) == [[0.1, 0.2]]
    assert embeddings.embed_query("question") == [0.3, 0.4]

    model_factory.assert_called_once()
    assert model.embed.call_args_list == [call("document"), call("question")]
