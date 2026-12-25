"""Run PoseDLLM inference for text, image, and SMPL pose inputs."""

from pathlib import Path
import argparse, json, torch
import torch.nn.functional as F
from torch import nn
from residual import PoseResidual
from condition import Condition
from language import CaptionPrior
from PIL import Image
from scipy.spatial.transform import Rotation
from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor
from transformers.modeling_utils import no_init_weights
from safetensors.torch import load_file
from mllm.models.llava import PoseDLMConfig, PoseDLMForCausalLM
from mllm.utils.smpl_utils import matrix_to_rotation_6d, axis_angle_to_matrix

folder = Path(__file__).resolve().parent
names = [
    "generate",
    "fix-smpl",
    "part-smpl",
    "fix-image",
    "human-image",
    "estimate",
    "part-image",
    "caption",
    "difference",
]
headers = [
    "Generate a human pose. ",
    "Adjust the source pose. ",
    "Edit the specified body parts. ",
    "Adjust the pictured pose. ",
    "Follow the human instruction. ",
    "Estimate the pictured pose. ",
    "Edit the specified parts in this image. ",
    "Describe this pose.",
    "Describe the changes between these poses.",
]
mask = 126336


class LoRA(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        self.a = nn.Linear(linear.in_features, 16, bias=False)
        self.b = nn.Linear(16, linear.out_features, bias=False)

    def forward(self, x):
        return self.linear(x) + 2 * self.b(self.a(x))


def load(path=folder, checkpoint=None):
    cfg = PoseDLMConfig.from_pretrained(path, local_files_only=True)
    cfg.delay_load = True
    cfg._attn_implementation = "sdpa"
    cfg.mm_vision_tower = str(path / "clip")
    with no_init_weights():
        m = PoseDLMForCausalLM(cfg)
        for layer in m.model.layers:
            for k in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                setattr(layer.self_attn, k, LoRA(getattr(layer.self_attn, k)))
        for k in ["pose_in", "pose_out"]:
            setattr(m, k, nn.Parameter(torch.empty(4096)))
        m.visual_norm = nn.LayerNorm(1024)
        m.visual_pos = nn.Parameter(torch.empty(1, 36, 4096))
        m.residual = PoseResidual()
        m.caption_prior = CaptionPrior(
            json.loads((path / "manifest.json").read_text())["caption_vocab"]
        )
        m.condition = Condition(
            json.loads((path / "manifest.json").read_text())["context_vocab"]
        )
        v = m.get_vision_tower()
        v.vision_tower = CLIPVisionModel(v.cfg_only)
    m.load_state_dict(
        load_file(checkpoint or path / "combined.safetensors"), strict=True, assign=True
    )
    v.image_processor = CLIPImageProcessor.from_pretrained(
        path / "clip", local_files_only=True
    )
    v.is_loaded = True
    torch.backends.mha.set_fastpath_enabled(False)
    return (
        AutoTokenizer.from_pretrained(path, local_files_only=True),
        m.eval().requires_grad_(False).cuda(),
    )


def image_tokens(m, images):
    with torch.autocast("cuda", enabled=False):
        ims = []
        for im in images:
            s = max(im.size)
            pad = Image.new("RGB", (s, s), (122, 116, 104))
            pad.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
            ims.append(pad)
        v = m.get_vision_tower()
        x = (
            v.image_processor.preprocess(ims, return_tensors="pt")["pixel_values"]
            .cuda()
            .half()
        )
        y = v(x)
        return (
            F.avg_pool2d(y.transpose(1, 2).float().reshape(len(ims), 1024, 24, 24), 4)
            .flatten(2)
            .transpose(1, 2)
            .half()
        )


def rotate(v):
    a, b = v.float().reshape(-1, 24, 3, 2).unbind(-1)
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, True) * a, dim=-1)
    return torch.stack((a, b, torch.linalg.cross(a, b)), dim=-1)


@torch.no_grad()
def run(m, tok, i, x, prompt, valid, vis, mode="fast"):
    b = len(x)
    length = 64 if i >= 7 else 32
    prior = None
    if i >= 7 and mode == "fast":
        prior = m.caption_prior(x, i - 7).softmax(-1)
        confidence = prior[:, :24].amax(-1).mean(1)
        # Model confidence controls the specialist's contribution. Keep 8B predictions for uncertain poses.
        weight = ((confidence - 0.55) * 1.8).clamp(0.0, 0.78)
        use_long = weight > 0
        if use_long.all():
            length = 160
            weight = weight[:, None].expand(-1, length)
        elif not use_long.any():
            prior = None
        else:
            # Keep the 64-slot default for low-confidence inputs even inside mixed batches.
            result = torch.full((b, 160), 126081, dtype=torch.long, device=x.device)
            for active in (use_long, ~use_long):
                part = run(
                    m, tok, i, x[active], prompt[active], valid[active], None, mode
                )
                result[active, : part.shape[1]] = part
            return result
    slot = len(tok.encode("The pose is", add_special_tokens=False))
    with torch.autocast("cuda", torch.bfloat16):
        text = m.model.embed_tokens(prompt)
        if 3 <= i <= 6:
            z = m.model.mm_projector(m.visual_norm(vis.float())).to(
                text.dtype
            ) + m.visual_pos.to(text.dtype)
        else:
            z = m.encode_poses(
                matrix_to_rotation_6d(axis_angle_to_matrix(x.reshape(-1, 24, 3)))
            ).reshape(b, -1, 4096)
        emb = torch.cat((z, text), 1)
        prompt_mask = valid
        valid = F.pad(valid, (z.shape[1], 0), value=i != 0)

        if i < 3 and mode == "fast":
            # Move only trailing padding to the left, so the pose slot directly follows
            # the instruction independent of the other prompts in the batch.
            pad = (~prompt_mask).sum(1)
            order = (
                torch.arange(emb.size(1), device=emb.device)[None] - pad[:, None]
            ) % emb.size(1)
            emb = emb.gather(1, order[..., None].expand_as(emb))
            valid = valid.gather(1, order)

        def hidden(a):
            ans = torch.where(
                (a == 126349)[:, :, None],
                m.pose_in.to(emb.dtype),
                m.model.embed_tokens(a),
            )
            return m.model(
                inputs_embeds=torch.cat((emb, ans), 1),
                attention_mask=F.pad(valid, (0, a.shape[1]), value=True),
                use_cache=False,
            ).last_hidden_state[:, -a.shape[1] :]

        if i < 7 and mode == "fast":
            resp = torch.tensor(
                tok.encode("The pose is", add_special_tokens=False) + [126349, 126081],
                device="cuda",
            ).expand(b, -1)
            h = hidden(resp)[:, slot]
            base = rotate(m.pose_decoder(h))
            if i >= 3:
                return base
            ctx = m.condition.context(
                prompt,
                prompt_mask,
                x,
                torch.full((b,), i, device=x.device, dtype=torch.long),
            )
            delta = m.residual(h, i, ctx)
            return rotate(base[..., :2].reshape(b, 144) + delta)
        ids = torch.full((b, length), mask, dtype=torch.long, device="cuda")
        if i < 7:
            ids[:, slot] = 126349
        unfilled = length - int(i < 7)
        rounds = 8 if mode == "fast" else 64 - int(i < 7)
        for j in range(1, rounds + 1):
            count = unfilled * j // rounds - unfilled * (j - 1) // rounds
            # Empty updates leave every input and the full deterministic attention mask unchanged.
            if count == 0:
                continue
            holes = ids == mask
            logits = m.lm_head(hidden(ids)[holes]).float()
            logits[:, mask] = -torch.inf
            if i < 7:
                logits[:, 126349] = -torch.inf
            probs = logits.softmax(-1)
            del logits
            if prior is not None:
                alpha = weight[holes][:, None]
                probs.mul_(1 - alpha)
                probs.index_add_(1, m.caption_prior.vocab, prior[holes] * alpha)
            prob, guess = probs.max(-1)
            del probs
            pi = torch.full_like(ids, -1, dtype=torch.float)
            pi[holes] = prob
            take = pi.topk(count, dim=1).indices
            new = ids.masked_scatter(holes, guess)
            ids.scatter_(1, take, new.gather(1, take))
        if i < 7:
            return rotate(m.pose_decoder(hidden(ids)[:, slot]))
        return ids


def decode(tok, i, a):
    if i < 7:
        return (
            Rotation.from_matrix(a.float().cpu().numpy().reshape(-1, 3, 3))
            .as_rotvec()
            .reshape(-1, 72)
            .tolist()
        )
    return [
        tok.decode(
            r[: r.index(126081)] if 126081 in r else r, skip_special_tokens=True
        ).strip()
        for r in a.cpu().tolist()
    ]


@torch.no_grad()
def predict(m, tok, task, instruction="", poses=None, image=None, mode="fast"):
    i = names.index(task)
    n = [0, 1, 1, 0, 0, 0, 0, 1, 2][i]
    if n != int(0 if poses is None else torch.as_tensor(poses).numel() / 72) or (
        n == 0 and poses is not None
    ):
        raise ValueError(f"{task} requires {n} poses")
    if (image is not None) != (3 <= i <= 6):
        raise ValueError("Image/task mismatch")
    if i in (0, 1, 2, 3, 4, 6) and not instruction.strip():
        raise ValueError("Missing instruction")
    if i in (5, 7, 8) and instruction:
        raise ValueError("This task uses a fixed question")
    x = (
        torch.zeros(1, 72)
        if not n
        else torch.as_tensor(poses, dtype=torch.float32).reshape(n, 72)
    )
    if not x.isfinite().all():
        raise ValueError("Nonfinite source")
    text = torch.tensor(
        [tok.encode(headers[i] + instruction, add_special_tokens=False)[:111]],
        device="cuda",
    )
    vis = image_tokens(m, [image.convert("RGB")]) if image is not None else None
    a = run(
        m,
        tok,
        i,
        x[None].cuda(),
        text,
        torch.ones_like(text, dtype=torch.bool),
        vis,
        mode,
    )
    return {
        "task": task,
        "mode": mode,
        "pose72" if i < 7 else "text": decode(tok, i, a)[0],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=names)
    p.add_argument("--text", default="")
    p.add_argument("--poses", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--mode", choices=["fast", "remask"], default="fast")
    p.add_argument("--checkpoint", type=Path, default=folder / "combined.safetensors")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    tok, m = load(checkpoint=a.checkpoint)
    r = predict(
        m,
        tok,
        a.task,
        a.text,
        json.loads(a.poses.read_text()) if a.poses else None,
        Image.open(a.image) if a.image else None,
        a.mode,
    )
    v = json.dumps(r, allow_nan=False)
    if a.output:
        a.output.write_text(v + "\n")
    else:
        print(v)
