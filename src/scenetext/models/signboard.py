"""VGG19 + attention GRU reader for the VietOCR vgg_seq2seq weights in SignboardText.

The class ordering, pooling and tensor layout follow pbcquoc/vietocr (vgg-seq2seq).
Only the local state dict is needed for training and inference.
"""

import math
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.models.vgg import cfgs, make_layers
from torchvision.transforms.functional import to_tensor

# Checkpoint order is significant. The first four outputs are PAD, SOS, EOS, MASK.
CHARS = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸ"
    "êÊềỀểỂễỄếẾệỆfFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌ"
    "ôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrRsStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰ"
    "vVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)
PAD, SOS, EOS = 0, 1, 2


def input_width(size: tuple[int, int]) -> int:
    w, h = size
    return max(32, min(512, 10 * math.ceil(int(32 * w / max(1, h)) / 10)))


def crop_tensor(image: Image.Image) -> torch.Tensor:
    width = input_width(image.size)
    return to_tensor(image.convert("RGB").resize((width, 32), Image.Resampling.LANCZOS))


class SignboardReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = make_layers(cfgs["E"], batch_norm=True)
        pools = iter(((2, 2), (2, 2), (2, 1), (2, 1), (1, 1)))
        for idx, layer in enumerate(self.features):
            if isinstance(layer, nn.MaxPool2d):
                self.features[idx] = nn.AvgPool2d(next(pools))
        self.projection = nn.Conv2d(512, 256, 1)
        self.encoder = nn.GRU(256, 256, bidirectional=True)
        self.initial = nn.Linear(512, 256)
        self.attention = nn.Linear(768, 256)
        self.energy = nn.Linear(256, 1, bias=False)
        self.embedding = nn.Embedding(len(CHARS) + 4, 256)
        self.decoder = nn.GRU(768, 256)
        self.classifier = nn.Linear(1024, len(CHARS) + 4)
        self.dropout = nn.Dropout(0.1)
        self.feature_dropout = nn.Dropout(0.5)

    @classmethod
    def load(cls, path: str | Path, device: str):
        reader = cls()
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in weights:
            if weights.get("chars") != CHARS:
                raise ValueError("incompatible SignboardText checkpoint character order")
            weights = weights["state_dict"]
        else:
            prefixes = {
                "cnn.model.features": "features",
                "cnn.model.last_conv_1x1": "projection",
                "transformer.encoder.rnn": "encoder",
                "transformer.encoder.fc": "initial",
                "transformer.decoder.attention.attn": "attention",
                "transformer.decoder.attention.v": "energy",
                "transformer.decoder.embedding": "embedding",
                "transformer.decoder.rnn": "decoder",
                "transformer.decoder.fc_out": "classifier",
            }
            converted = {}
            for key, value in weights.items():
                for prefix, new in prefixes.items():
                    if key.startswith(prefix + "."):
                        key = new + key[len(prefix) :]
                        break
                converted[key] = value
            weights = converted
        reader.load_state_dict(weights, strict=True)
        return reader.to(device).eval()

    def encode(self, images):
        x = self.projection(self.feature_dropout(self.features(images)))
        x = x.transpose(2, 3).flatten(2).permute(2, 0, 1)
        memory, hidden = self.encoder(self.dropout(x))
        return memory.transpose(0, 1), self.initial(torch.cat(hidden.unbind(0), dim=1)).tanh()

    def step(self, tokens, memory, hidden):
        query = hidden[:, None].expand(-1, memory.shape[1], -1)
        scores = self.energy(self.attention(torch.cat((query, memory), dim=2)).tanh())
        context = (scores.softmax(dim=1) * memory).sum(dim=1)
        embedded = self.dropout(self.embedding(tokens))
        _, state = self.decoder(torch.cat((embedded, context), dim=1)[None], hidden[None])
        hidden = state[0]
        return self.classifier(torch.cat((hidden, context, embedded), dim=1)), hidden

    def forward(self, images, inputs):
        memory, hidden = self.encode(images)
        outputs = []
        for tokens in inputs.unbind(1):
            logits, hidden = self.step(tokens, memory, hidden)
            outputs.append(logits)
        return torch.stack(outputs, dim=1)

    @torch.inference_mode()
    def decode(self, images, max_length=128):
        memory, hidden = self.encode(images)
        tokens = torch.full((len(images),), SOS, device=images.device, dtype=torch.long)
        finished = torch.zeros_like(tokens, dtype=torch.bool)
        seq, confidence = [], []
        for _ in range(max_length):
            logits, hidden = self.step(tokens, memory, hidden)
            scores, tokens = logits.softmax(dim=1).max(dim=1)
            tokens = tokens.masked_fill(finished, EOS)
            seq.append(tokens)
            confidence.append(scores)
            finished = finished | (tokens == EOS)
            if finished.all():
                break
        results = []
        for ids, probs in zip(
            torch.stack(seq, 1).tolist(), torch.stack(confidence, 1).tolist(), strict=True
        ):
            chars = [(CHARS[i - 4], p) for i, p in zip(ids, probs, strict=True) if i >= 4]
            results.append(
                ("".join(c for c, _ in chars), sum(p for _, p in chars) / max(1, len(chars)))
            )
        return results

    def recognize(self, crops, batch_size=32):
        # Batch equal widths so right padding cannot change a bidirectional encoder's state.
        device = next(self.parameters()).device
        out = [("", 0.0)] * len(crops)
        for start in range(0, len(crops), batch_size):
            groups = defaultdict(list)
            for i, crop in enumerate(crops[start : start + batch_size], start):
                tensor = crop_tensor(crop)
                groups[tensor.shape[-1]].append((i, tensor))
            for group in groups.values():
                images = torch.stack([v for _, v in group]).to(device)
                for (i, _), result in zip(group, self.decode(images), strict=True):
                    out[i] = result
        return out
