"""The ctstream model core against the transformers reference implementation, and the MLX port against the core."""
import numpy as np
import pytest
import torch

from ctstream.model import MODEL_ID, load

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def core():
    return load("cpu", graph=False)  # fp32, eager


def test_core_matches_transformers(core, clip):
    transformers = pytest.importorskip("transformers")
    model, features, processor = core
    processor.feature_extractor.dither = 0.0
    ref = transformers.CohereAsrV2ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.float32).eval()
    inputs = processor.apply_transcription_request(audio=clip, language="pl", sampling_rate=16000, return_tensors="pt")
    n = int(inputs["attention_mask"].sum())
    with torch.no_grad():
        encoded = ref.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])
        enc_ref = encoded.last_hidden_state[0]
        text_ref = processor.decode(ref.generate(**{k: v for k, v in inputs.items() if k != "audio_chunk_index"},
                                                 max_new_tokens=256), skip_special_tokens=True)[0]
    feats = features(torch.from_numpy(clip))
    assert (feats - inputs["input_features"][0, :n]).abs().max() < 1e-3
    enc = model.encode(feats)
    enc_ref = enc_ref[: enc.shape[0]]
    assert ((enc - enc_ref).norm() / enc_ref.norm()) < 1e-3
    ids = model.decode(enc, model.prompt_ids(processor.tokenizer, "pl"))
    assert processor.tokenizer.decode(ids, skip_special_tokens=True).strip() == text_ref.strip()


def test_mlx_matches_core(core, clip):
    mx = pytest.importorskip("mlx.core")
    from ctstream.mlx_model import MLXCore
    model, features, processor = core
    port = MLXCore(model, dtype=mx.float32)
    feats = features(torch.from_numpy(clip))
    enc, enc_mlx = model.encode(feats), torch.from_numpy(np.array(port.encode(feats)))
    assert ((enc - enc_mlx).norm() / enc.norm()) < 1e-3
    prompt = model.prompt_ids(processor.tokenizer, "pl")
    assert port.decode(mx.array(enc.numpy()), prompt) == model.decode(enc, prompt)


def test_cuda_graphs_match_core(core, clip):
    if not torch.cuda.is_available():
        pytest.skip("needs an NVIDIA GPU")
    model, features, processor = core
    gpu, gpu_features, _ = load("cuda", dtype=torch.float16)  # what ctstream.load("cuda") runs: fp16, CUDA Graphs
    x = torch.from_numpy(clip)
    enc, enc_gpu = model.encode(features(x)), gpu.encode(gpu_features(x)).float().cpu()
    assert ((enc - enc_gpu).norm() / enc.norm()) < 1e-2                     # fp16 vs fp32
    prompt = model.prompt_ids(processor.tokenizer, "pl")
    assert gpu.decode(gpu.encode(gpu_features(x)), prompt) == model.decode(enc, prompt)
