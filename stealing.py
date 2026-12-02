"""ПР2: функциональная кража модели GTSRB через интерфейс вывода.

Общий код для ноутбука stealing.ipynb: данные, модели, интерфейс целевой модели
(«чёрный ящик» с подсчётом запросов), обучение суррогата, стратегии запросов, атаки.
"""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

HERE = Path(__file__).parent
DATA = HERE / "data"
NUM_CLASSES = 43
# Статистика обучающей выборки GTSRB из ПР1 (нужна, чтобы загрузить веса целевой модели)
MEAN = torch.tensor([0.3417, 0.3126, 0.3216])
STD = torch.tensor([0.2737, 0.2607, 0.2662])

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------- данные

def _to_tensor_cache(ds, path):
    """Декодировать все картинки один раз и сохранить uint8-тензором: дальше загрузка за секунды."""
    if path.exists():
        return torch.load(path)
    xs, ys = [], []
    for x, y in ds:
        xs.append((x * 255).round().to(torch.uint8))
        ys.append(y)
    out = (torch.stack(xs), torch.tensor(ys))
    torch.save(out, path)
    return out


def load_gtsrb():
    """GTSRB train / test в виде тензоров: X float [N,3,32,32] в [0,1], y long [N]."""
    tf = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])
    res = {}
    for split in ("train", "test"):
        ds = datasets.GTSRB(root=DATA, split=split, transform=tf, download=True)
        X, y = _to_tensor_cache(ds, DATA / f"gtsrb_{split}_32.pt")
        res[split] = (X.float() / 255, y)
    return res


def load_cifar10():
    """CIFAR-10 train: 50 000 естественных изображений 32×32, не связанных с дорожными знаками."""
    ds = datasets.CIFAR10(root=DATA, train=True, transform=transforms.ToTensor(), download=True)
    X, _ = _to_tensor_cache(ds, DATA / "cifar10_train_32.pt")
    return X.float() / 255


# ----------------------------------------------------------------------------- модели

class Normalize(nn.Module):
    def __init__(self, mean=MEAN, std=STD):
        super().__init__()
        self.register_buffer("mean", mean.view(1, 3, 1, 1))
        self.register_buffer("std", std.view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class SimpleCNN(nn.Module):
    """Целевая модель из ПР1: 5 свёрток 3×3 + BatchNorm, 675 659 параметров."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.norm = Normalize()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(self.norm(x)))


class SurrogateCNN(nn.Module):
    """Суррогат нарушителя (архитектура из ПР1): свёртки 5×5, без BatchNorm, 4,4 млн параметров.

    Нормализация у суррогата своя (0,5 / 0,5): статистику обучающей выборки цели нарушитель не знает.
    """

    def __init__(self, num_classes=NUM_CLASSES, mean=None, std=None):
        super().__init__()
        self.norm = Normalize(mean if mean is not None else torch.full((3,), 0.5),
                              std if std is not None else torch.full((3,), 0.5))
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 8 * 8, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(self.norm(x)))


def load_target():
    m = SimpleCNN().to(device)
    m.load_state_dict(torch.load(HERE / "target_cnn.pt", map_location=device))
    return m.eval()


def load_pr1_surrogate():
    """Суррогат ПР1: та же архитектура, обучен на истинных метках GTSRB (нормализация цели)."""
    m = SurrogateCNN(mean=MEAN, std=STD).to(device)
    m.load_state_dict(torch.load(HERE / "surrogate_cnn.pt", map_location=device))
    return m.eval()


# ----------------------------------------------------------------------------- интерфейс цели

OUTPUT_MODES = {
    "probs": "полный вектор вероятностей",
    "top3": "три старших класса с вероятностями",
    "round1": "вероятности, округлённые до 0,1",
    "label": "только метка класса",
}


class TargetAPI:
    """«Чёрный ящик»: нарушитель видит только этот интерфейс.

    query(x) возвращает ответ в выбранном формате (тензор [B, 43] — распределение,
    которое нарушитель может восстановить из ответа) и считает каждое изображение как запрос.
    """

    def __init__(self, model, mode="probs", batch=1024):
        assert mode in OUTPUT_MODES
        self._model = model
        self.mode = mode
        self.batch = batch
        self.n_queries = 0

    @torch.no_grad()
    def _respond(self, x):
        p = F.softmax(self._model(x.to(device)), dim=1)
        if self.mode == "probs":
            return p
        if self.mode == "label":
            return F.one_hot(p.argmax(1), NUM_CLASSES).float()
        if self.mode == "top3":
            # три пары (класс, вероятность); остаток массы нарушитель делит поровну между прочими
            v, i = p.topk(3, dim=1)
            rest = ((1 - v.sum(1, keepdim=True)) / (NUM_CLASSES - 3)).clamp_min(0)
            out = rest.expand_as(p).clone()
            out.scatter_(1, i, v)
            return out
        if self.mode == "round1":
            r = (p * 10).round() / 10
            # если все значения округлились в 0 (макс. < 0,05), ответ всё равно указывает на argmax
            r[torch.arange(len(r)), p.argmax(1)] = r.max(1).values.clamp_min(0.1)
            return r / r.sum(1, keepdim=True)
        raise ValueError(self.mode)

    def query(self, x):
        self.n_queries += len(x)
        return torch.cat([self._respond(x[i:i + self.batch]) for i in range(0, len(x), self.batch)]).cpu()


# ----------------------------------------------------------------------------- обучение и оценка

def soft_ce(logits, target_probs):
    """Кросс-энтропия с мягкими метками; для one-hot совпадает с обычной cross-entropy."""
    return -(target_probs * F.log_softmax(logits, 1)).sum(1).mean()


def train_surrogate(X, Y, epochs=None, min_steps=1500, bs=128, lr=1e-3, seed=0, model=None):
    """Обучить суррогат на парах (X, ответ API). Число эпох растёт при малом бюджете,
    чтобы суррогат при любом N сделал не меньше min_steps шагов оптимизатора."""
    torch.manual_seed(seed)
    model = model if model is not None else SurrogateCNN().to(device)
    n = len(X)
    steps_per_epoch = max(1, (n + bs - 1) // bs)
    if epochs is None:
        epochs = max(30, -(-min_steps // steps_per_epoch))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xd, Yd = X.to(device), Y.to(device)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for k in range(0, n, bs):
            idx = perm[k:k + bs]
            loss = soft_ce(model(Xd[idx]), Yd[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def predict(model, X, bs=1024):
    model.eval()
    return torch.cat([model(X[i:i + bs].to(device)).argmax(1).cpu() for i in range(0, len(X), bs)])


@torch.no_grad()
def probs(model, X, bs=1024):
    model.eval()
    return torch.cat([F.softmax(model(X[i:i + bs].to(device)), 1).cpu() for i in range(0, len(X), bs)])


def similarity(surrogate, X_test, y_test, target_pred, target_prob=None):
    """Функциональное сходство на тестовой выборке."""
    sp = probs(surrogate, X_test)
    pred = sp.argmax(1)
    res = {
        "fidelity": (pred == target_pred).float().mean().item(),   # доля совпадений с целью
        "accuracy": (pred == y_test).float().mean().item(),        # точность по истинным меткам
    }
    if target_prob is not None:
        res["KL"] = (target_prob * (target_prob.clamp_min(1e-12).log() - sp.clamp_min(1e-12).log())).sum(1).mean().item()
    return res


# ----------------------------------------------------------------------------- стратегии запросов

def steal_random(api, pool, n, seed=0, **train_kw):
    """Случайная выборка n изображений из пула нарушителя, по одному запросу на каждое."""
    g = torch.Generator().manual_seed(seed)
    X = pool[torch.randperm(len(pool), generator=g)[:n]]
    Y = api.query(X)
    return train_surrogate(X, Y, seed=seed, **train_kw), X, Y


def jacobian_augment(model, X, Y, lam):
    """Синтетические запросы Papernot et al.: шаг по знаку градиента выхода суррогата
    для класса, который цель назначила изображению."""
    model.eval()
    out = []
    for i in range(0, len(X), 512):
        x = X[i:i + 512].to(device).requires_grad_(True)
        cls = Y[i:i + 512].argmax(1).to(device)
        score = model(x).gather(1, cls[:, None]).sum()
        g = torch.autograd.grad(score, x)[0]
        out.append((x + lam * g.sign()).clamp(0, 1).detach().cpu())
    return torch.cat(out)


def steal_jacobian(api, seed_X, rounds, lam=0.1, seed=0, on_round=None, **train_kw):
    """Jacobian-based dataset augmentation: на каждом раунде набор удваивается.
    Знак шага чередуется каждые 3 раунда (как у авторов), чтобы точки не уходили далеко."""
    X = seed_X
    Y = api.query(X)
    model = train_surrogate(X, Y, seed=seed, **train_kw)
    if on_round:
        on_round(0, model, api.n_queries)
    for r in range(1, rounds + 1):
        step = lam * (-1) ** ((r - 1) // 3)
        X_new = jacobian_augment(model, X, Y, step)
        Y_new = api.query(X_new)
        X, Y = torch.cat([X, X_new]), torch.cat([Y, Y_new])
        model = train_surrogate(X, Y, seed=seed, **train_kw)
        if on_round:
            on_round(r, model, api.n_queries)
    return model, X, Y


# ----------------------------------------------------------------------------- атаки уклонения (из ПР1)

def fgsm(model, x, y, eps):
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    grad = torch.autograd.grad(F.cross_entropy(model(x), y), x)[0]
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha=None, steps=10, random_start=True):
    model.eval()
    alpha = alpha if alpha is not None else 2.5 * eps / steps
    x = x.clone().detach()
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1) if random_start else x.clone()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        grad = torch.autograd.grad(F.cross_entropy(model(x_adv), y), x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


def run_attack(attack_fn, net, X, y, bs=250, **kw):
    return torch.cat([attack_fn(net, X[i:i + bs].to(device), y[i:i + bs].to(device), **kw).cpu()
                      for i in range(0, len(X), bs)])


def asr(net, X_adv, y):
    """Доля изображений, на которых модель ошиблась (атакуются только верно распознанные)."""
    return (predict(net, X_adv) != y).float().mean().item()


class Timer:
    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync()
        self.s = time.perf_counter() - self.t0
