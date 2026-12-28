"""Reads what the placement needs from a GGUF file: metadata, tensor sizes, MoE layers. No dependency."""
from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

from .i18n import tr

# ggml type: name, block size, bytes per block
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 104), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
_EXPERT = re.compile(r"blk\.(\d+)\.ffn_(up|gate|down|gate_up)_exps\.weight$")
_OLD_EXPERT = re.compile(r"blk\.\d+\.ffn_(up|gate|down)\.\d+\.weight$")  # files of early 2024, refused by llama.cpp too
_SPLIT = re.compile(r"-(\d{5,})-of-(\d{5,})\.gguf$")  # llama_split_path of llama.cpp

# the same list as llm_arch_supports_expert_placement() of the engine: small random models keep their logits with spread experts (test-llama-archs --expert-placement)
ENGINE_ARCHS = {
    "afmoe", "arctic", "bailingmoe", "bailingmoe2", "bailingmoe3", "beam", "clover_moe", "cohere2moe", "dbrx", "deepseek", "deepseek2", "deepseek32",
    "deepseek4", "deepseek41", "dots1", "dots3note", "ergo", "ernie4_5-moe", "exaone-moe", "flint", "gemma4", "glm-dsa", "glm4moe", "glm5-next",
    "gpt-oss", "granite", "granitehybrid", "granitemoe", "grok", "grovemoe", "hunyuan-moe", "hy_v3", "hy_v4", "hy_v4_flash", "inkling2", "k2-horizon", "kimi-k3",
    "kimi-k31", "kimi-linear", "kolibri1", "laguna", "lfm2moe", "llada-moe", "llama", "llama4", "maion-coder", "maple", "mellum", "metis16", "mimo2",
    "minicpm", "minicpm5_moe", "minimax-01", "minimax-m2", "minimax-m3", "mistral-large4", "mistral3", "mistral4", "muse-spark", "nemotron_h_moe", "olmoe", "phimoe",
    "qwen2moe", "qwen35moe", "qwen3moe", "qwen3next", "qwen3vlmoe", "qwen4exp", "raon1", "rnd1", "smallthinker", "xing4_0", "zonos3"
}
MEASURED_ARCHS = {"gemma4", "qwen4exp"}  # speed and quality measured with a real model
MEASURED_DENSE = {"llama", "qwen35"}  # speed only


class GGUFError(ValueError):
    pass


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]
    type_name: str
    size: int


@dataclass
class MoeLayer:
    index: int
    n_expert: int
    expert_bytes: int  # all the weights of one expert
    types: tuple[str, ...]
    auxiliary: bool = False  # MTP or other module after the main layers


@dataclass
class Model:
    path: Path
    files: list[Path]
    arch: str
    name: str
    n_layer: int
    n_auxiliary: int
    n_expert: int
    n_expert_used: int
    n_expert_shared: int
    n_ctx_train: int
    size: int
    fingerprint: str
    layers: list[MoeLayer] = field(default_factory=list)
    old_format: bool = False  # one tensor for each expert
    writes: bool = True  # generates text: not an embedding model, nor the vision part of another one

    @property
    def dense(self) -> bool:
        """No experts at all: only the split between the devices, the batches and the drafts can be tuned."""
        return not self.layers and not self.old_format and not self.n_expert and self.writes

    @property
    def main_layers(self) -> list[MoeLayer]:
        return [layer for layer in self.layers if not layer.auxiliary]

    @property
    def expert_sizes(self) -> list[int]:
        """Bytes of one expert for each main layer, 0 for a layer without experts."""
        found = {layer.index: layer.expert_bytes for layer in self.main_layers}
        return [found.get(i, 0) for i in range(self.n_layer - self.n_auxiliary)]

    def caution(self) -> str | None:
        if self.unsupported_reason() or self.arch in (MEASURED_DENSE if self.dense else MEASURED_ARCHS):
            return None
        if self.dense:
            return tr(f"architecture dense '{self.arch}' : pas encore essayee, les essais de cette machine diront la vitesse", f"dense architecture '{self.arch}': not tried yet, the trials on this machine will tell the speed")
        return tr(f"architecture '{self.arch}' : calculs verifies sur un petit modele de test seulement, les essais de cette machine diront la vitesse", f"architecture '{self.arch}': calculations checked on a small test model only, the trials on this machine will tell the speed")

    def unsupported_reason(self) -> str | None:
        """None if the application can tune this model."""
        if self.old_format:
            return tr("fichier MoE trop ancien, que llama.cpp ne lit plus : telechargez une version plus recente de ce modele", "this MoE file is too old, llama.cpp no longer reads it: download a more recent version of this model")
        if self.dense:
            return None
        if not self.writes:
            return tr("ce fichier n'est pas un modele qui ecrit du texte (vision, recherche ou vocabulaire) : choisissez le modele principal", "this file is not a model that writes text (vision, embedding or vocabulary): choose the main model")
        if not self.layers:
            return tr("aucun expert trouve dans ce modele MoE", "no expert found in this MoE model")
        if self.arch not in ENGINE_ARCHS:
            return tr(f"architecture '{self.arch}' non validee avec le moteur (validees : {', '.join(sorted(ENGINE_ARCHS))})", f"architecture '{self.arch}' not validated with the engine (validated: {', '.join(sorted(ENGINE_ARCHS))})")
        if len({layer.n_expert for layer in self.layers}) != 1:
            return tr("nombre d'experts different selon les couches", "the number of experts is not the same in all the layers")
        return None

    def to_dict(self) -> dict:
        return {"arch": self.arch, "name": self.name, "fingerprint": self.fingerprint, "n_layer": self.n_layer, "n_auxiliary": self.n_auxiliary,
                "n_expert": self.n_expert, "n_expert_used": self.n_expert_used}


class _Reader:
    def __init__(self, f, name):
        self.f, self.name = f, name

    def raw(self, n):
        data = self.f.read(n)
        if len(data) != n:
            raise GGUFError(tr(f"{self.name} : fichier tronque", f"{self.name}: truncated file"))
        return data

    def scalar(self, fmt):
        return struct.unpack("<" + fmt, self.raw(struct.calcsize("<" + fmt)))[0]

    def string(self):
        n = self.scalar("Q")
        if n > 1 << 30:
            raise GGUFError(tr(f"{self.name} : chaine invalide", f"{self.name}: invalid string"))
        return self.raw(n).decode("utf-8", "replace")

    def value(self, kind):
        if kind in _SCALARS:
            return self.scalar(_SCALARS[kind])
        if kind == _STRING:
            return self.string()
        if kind != _ARRAY:
            raise GGUFError(tr(f"{self.name} : type de metadonnee inconnu ({kind})", f"{self.name}: unknown metadata type ({kind})"))
        item, n = self.scalar("I"), self.scalar("Q")
        if item in _SCALARS:
            fmt = _SCALARS[item]
            size = struct.calcsize("<" + fmt) * n
            if n > 4096:  # tokenizer tables are not needed
                self.f.seek(size, 1)
                return None
            return list(struct.unpack(f"<{n}{fmt}", self.raw(size)))
        if n > 4096 and item == _STRING:
            for _ in range(n):
                self.f.seek(self.scalar("Q"), 1)
            return None
        return [self.value(item) for _ in range(n)]


def _read_file(path: Path) -> tuple[dict, list[Tensor]]:
    with open(path, "rb") as f:
        r = _Reader(f, path.name)
        if r.raw(4) != b"GGUF":
            raise GGUFError(tr(f"{path.name} : ce n'est pas un fichier GGUF", f"{path.name}: not a GGUF file"))
        version = r.scalar("I")
        if version not in (2, 3):
            raise GGUFError(tr(f"{path.name} : version GGUF {version} non prise en charge", f"{path.name}: GGUF version {version} is not supported"))
        n_tensors, n_kv = r.scalar("Q"), r.scalar("Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(r.scalar("I"))
        tensors, end = [], 0
        for _ in range(n_tensors):
            name = r.string()
            shape = tuple(r.scalar("Q") for _ in range(r.scalar("I")))
            kind = r.scalar("I")
            offset = r.scalar("Q")
            if kind not in GGML_TYPES:
                raise GGUFError(tr(f"{path.name} : type de tenseur inconnu ({kind}) pour {name}", f"{path.name}: unknown tensor type ({kind}) for {name}"))
            type_name, block, size = GGML_TYPES[kind]
            n = 1
            for d in shape:
                n *= d
            tensors.append(Tensor(name, shape, type_name, n // block * size))
            end = max(end, offset + tensors[-1].size)
        if tensors:
            align = kv.get("general.alignment", 32)
            end += (f.tell() + align - 1) // align * align
            size = f.seek(0, 2)
            if size < end:
                raise GGUFError(tr(f"{path.name} : fichier incomplet, {size / 2**20:.1f} Mio sur {end / 2**20:.1f} (telechargement interrompu ?)", f"{path.name}: incomplete file, {size / 2**20:.1f} MiB out of {end / 2**20:.1f} (interrupted download?)"))
        return kv, tensors


def _part(path: Path, i: int) -> Path:
    m = _SPLIT.search(path.name)
    return path.with_name(f"{path.name[:m.start()]}-{i:05}-of-{int(m.group(2)):05}.gguf")


def first_part(path: str) -> str:
    """llama.cpp only loads a split model from its first file."""
    m = _SPLIT.search(path)
    return path if not m or int(m.group(1)) == 1 else str(_part(Path(path), 1))


def short_name(path: Path) -> str:
    """Name of the model for the programs that use the server: the file without its folder, its part and its extension."""
    return _SPLIT.sub("", path.name).removesuffix(".gguf").replace(",", "-")  # the engine reads a comma as a second name


def split_files(path: Path) -> list[Path]:
    m = _SPLIT.search(path.name)
    if not m:
        return [path]
    number, count = int(m.group(1)), int(m.group(2))
    if not 1 <= number <= count:
        raise GGUFError(tr(f"{path.name} : numero de partie invalide", f"{path.name}: invalid part number"))
    present = {f.name for f in path.parent.iterdir()} if path.parent.is_dir() else set()
    files = [_part(path, i) for i in range(1, count + 1)]
    missing = [f.name for f in files if f.name not in present]
    if missing:
        more = tr(f" et {len(missing) - 5} autres", f" and {len(missing) - 5} others") if len(missing) > 5 else ""
        raise GGUFError(tr(f"modele incomplet, {len(missing)} partie(s) sur {count} manquante(s) : {', '.join(missing[:5])}{more}", f"incomplete model, {len(missing)} part(s) out of {count} missing: {', '.join(missing[:5])}{more}"))
    return files


def _read_parts(files: list[Path]) -> tuple[dict, list[Tensor]]:
    """Metadata of the first file and tensors of all of them, with the checks of the llama.cpp loader."""
    kv, tensors, names = {}, [], set()
    for i, f in enumerate(files):
        part, found = _read_file(f)
        count, number = part.get("split.count", 0), part.get("split.no", 0)
        if len(files) == 1 and count > 1:
            raise GGUFError(tr(f"{f.name} : partie {number + 1} d'un modele en {count} fichiers, renommee. Nom attendu : <modele>-{number + 1:05}-of-{count:05}.gguf", f"{f.name}: part {number + 1} of a model in {count} files, renamed. Expected name: <model>-{number + 1:05}-of-{count:05}.gguf"))
        if len(files) > 1 and (count, number) != (len(files), i):
            raise GGUFError(tr(f"{f.name} : partie incompatible, ses metadonnees indiquent la partie {number + 1} sur {count}", f"{f.name}: incompatible part, its metadata says part {number + 1} of {count}"))
        if i and part.get("general.architecture", kv.get("general.architecture")) != kv.get("general.architecture"):
            raise GGUFError(tr(f"{f.name} : partie incompatible, elle vient d'un autre modele", f"{f.name}: incompatible part, it comes from another model"))
        twice = names.intersection(t.name for t in found)
        if twice:
            raise GGUFError(tr(f"{f.name} : partie incompatible, tenseur deja present dans une autre partie : {min(twice)}", f"{f.name}: incompatible part, tensor already present in another part: {min(twice)}"))
        names.update(t.name for t in found)
        tensors += found
        kv = kv or part
    expected = kv.get("split.tensors.count", len(tensors))
    if len(files) > 1 and expected != len(tensors):
        raise GGUFError(tr(f"parties incompatibles : {len(tensors)} tenseurs trouves, {expected} attendus", f"incompatible parts: {len(tensors)} tensors found, {expected} expected"))
    return kv, tensors


def list_models(folder: str | Path) -> list[Path]:
    """One entry for each model of a folder: the first file, present or not, stands for a split model."""
    return sorted({Path(first_part(str(f))) for f in Path(folder).glob("*.gguf")})


def read_model(path: str | Path) -> Model:
    path = Path(path)
    files = split_files(path)
    kv, tensors = _read_parts(files)
    arch = kv.get("general.architecture")
    if not arch:
        raise GGUFError(tr("architecture absente des metadonnees", "no architecture in the metadata"))

    def get(key, default=0):
        value = kv.get(f"{arch}.{key}", default)
        return max(value) if isinstance(value, list) and value else value or default

    n_block, n_aux = int(get("block_count")), int(get("nextn_predict_layers"))
    layers: dict[int, dict] = {}
    for t in tensors:
        m = _EXPERT.match(t.name)
        if not m:
            continue
        if len(t.shape) != 3:
            raise GGUFError(tr(f"{t.name} : dimensions inattendues {t.shape}", f"{t.name}: unexpected dimensions {t.shape}"))
        layer = layers.setdefault(int(m.group(1)), {"n": t.shape[2], "bytes": 0, "types": []})
        if layer["n"] != t.shape[2]:
            raise GGUFError(tr(f"{t.name} : nombre d'experts incoherent", f"{t.name}: inconsistent number of experts"))
        layer["bytes"] += t.size // t.shape[2]
        layer["types"].append(t.type_name)

    # sizes and types identify the quantized model without reading the weights
    h = hashlib.sha256(arch.encode())
    for t in sorted(tensors, key=lambda t: t.name):
        h.update(f"{t.name}|{t.shape}|{t.type_name}\n".encode())
    h.update(str(kv.get("general.name", "")).encode())

    return Model(path=files[0], files=files, arch=arch, name=str(kv.get("general.name", path.stem)), n_layer=n_block, n_auxiliary=n_aux,
                 n_expert=int(get("expert_count")), n_expert_used=int(get("expert_used_count")), n_expert_shared=int(get("expert_shared_count")),
                 n_ctx_train=int(get("context_length")), size=sum(t.size for t in tensors), fingerprint=h.hexdigest()[:32],
                 layers=[MoeLayer(i, v["n"], v["bytes"], tuple(v["types"]), i >= n_block - n_aux) for i, v in sorted(layers.items())],
                 old_format=not layers and any(_OLD_EXPERT.match(t.name) for t in tensors),
                 writes=bool(layers) or n_block > 0 and int(get("context_length")) > 0 and any(t.name == "token_embd.weight" for t in tensors)
                 and f"{arch}.pooling_type" not in kv and "bert" not in arch)
