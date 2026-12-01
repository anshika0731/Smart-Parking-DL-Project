"""Runs every from-scratch experiment (Units I-III) and writes figures + results.json."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from smartpark.scratch import learning_rules as LR
from smartpark.scratch.mlp import MLP
from smartpark.scratch.neurons import ACTIVATIONS, Perceptron, SigmoidNeuron, mcp_logic_gates, step
from smartpark.scratch.optimizers import OPTIMIZERS, accuracy, train
from smartpark.scratch.rbm import RBM
from smartpark.scratch.tensor_sandbox import (numerical_grad_check, standardize, svd_analysis, tensor_demo,
                                              to_features)
from smartpark.utils import experiment_dir, get_logger, save_json, set_seed, use_agg_backend

log = get_logger(__name__)


def load_scratch_data(cfg):
    p = Path(cfg["paths"]["processed"])
    sc = cfg["scratch"]
    tr, te = np.load(p / "patches_train.npz"), np.load(p / "patches_test.npz")
    rng = np.random.default_rng(cfg["seed"])
    itr = rng.permutation(len(tr["y"]))[: sc["n_train"]]
    ite = rng.permutation(len(te["y"]))[: sc["n_test"]]
    side = sc["input_side"]
    Ftr, Fte = to_features(tr["X"][itr], side), to_features(te["X"][ite], side)
    return tr["X"][itr], Ftr, tr["y"][itr].astype(float), Fte, te["y"][ite].astype(float), side


def make_augment(side):
    def aug(xb, rng):
        x = xb.reshape(-1, side, side)
        flip = rng.random(len(x)) < 0.5
        x = np.where(flip[:, None, None], x[:, :, ::-1], x)          # horizontal flip
        x = x + rng.normal(0, 0.15, (len(x), 1, 1))                   # brightness (weather) jitter
        x = x + rng.normal(0, 0.05, x.shape)                          # sensor noise
        return x.reshape(len(x), -1)
    return aug


def run(cfg) -> dict:
    use_agg_backend()
    import matplotlib.pyplot as plt

    set_seed(cfg["seed"])
    out = experiment_dir(cfg, "scratch")
    fig_dir = out / "figures"
    sc = cfg["scratch"]
    Xraw, Ftr, ytr, Fte, yte, side = load_scratch_data(cfg)
    Ztr, Zte = standardize(Ftr, Fte)
    # hold out 15% of train for validation (test stays untouched until the end)
    nv = max(50, int(0.15 * len(Ztr)))
    Zva, yva, Ztr2, ytr2 = Ztr[:nv], ytr[:nv], Ztr[nv:], ytr[nv:]
    R: dict = {"data": {"n_train": len(Ztr2), "n_val": nv, "n_test": len(Zte), "features": Ztr.shape[1],
                        "occupied_frac_train": float(ytr.mean())}}

    # ---- Unit II: tensors + SVD
    R["tensors"] = tensor_demo(Xraw)
    R["svd"] = svd_analysis(Ftr, ytr, side, fig_dir)

    # ---- Unit I: neurons and activations
    R["mcculloch_pitts"] = {k: {str(a): v for a, v in t.items()} for k, t in mcp_logic_gates().items()}
    z = np.linspace(-5, 5, 400)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(z, step(z), label="step")
    for name in ("sigmoid", "tanh", "relu"):
        f, df = ACTIVATIONS[name]
        ax[0].plot(z, f(z), label=name)
        ax[1].plot(z, df(z), label=f"{name}'")
    ax[0].set(title="Activations", ylim=(-1.3, 2))
    ax[1].set(title="Derivatives (gradient flow)")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.savefig(fig_dir / "activations.png", dpi=120); plt.close(fig)
    perc = Perceptron(Ztr2.shape[1], lr=0.01)
    perc.fit(Ztr2, ytr2, epochs=10)
    sig = SigmoidNeuron(Ztr2.shape[1], lr=0.5)
    sig.fit(Ztr2, ytr2, epochs=100)
    R["single_neurons"] = {"perceptron_step_test_acc": float((perc.predict(Zte) == yte).mean()),
                           "sigmoid_neuron_test_acc": float(((sig.predict_proba(Zte) > .5) == yte).mean())}
    # step vs sigmoid vs tanh hidden units in an MLP (step is non-differentiable -> cannot be trained by backprop)
    act_cmp = {}
    for act in ("sigmoid", "tanh", "relu"):
        m = MLP(Ztr.shape[1], sc["hidden"], act, "xavier", seed=cfg["seed"])
        h = train(m, OPTIMIZERS["momentum"](lr=sc["lr"]), Ztr2, ytr2, Zva, yva, sc["epochs"], sc["batch_size"])
        act_cmp[act] = {"val_acc": h["val_acc"][-1], "curve": h["val_loss"]}
    R["activation_comparison"] = {k: v["val_acc"] for k, v in act_cmp.items()}

    # ---- gradient checking
    gc_model = MLP(Ztr.shape[1], (16, 8), "tanh", "xavier", batchnorm=True, l2=1e-3, seed=0)
    R["gradient_check"] = numerical_grad_check(gc_model, Ztr[:32].astype(np.float64), ytr[:32])
    log.info("gradient check max rel. error = %.2e", R["gradient_check"]["max_relative_error"])

    # ---- optimiser comparison (batch GD vs SGD vs Momentum vs Nesterov vs Adam)
    opt_runs = {"batch_GD": ("sgd", None, sc["lr"] * 4), "SGD": ("sgd", sc["batch_size"], sc["lr"]),
                "Momentum": ("momentum", sc["batch_size"], sc["lr"]),
                "Nesterov": ("nesterov", sc["batch_size"], sc["lr"]),
                "Adam": ("adam", sc["batch_size"], 1e-3)}
    R["optimizers"] = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (opt, bs, lr) in opt_runs.items():
        m = MLP(Ztr.shape[1], sc["hidden"], "relu", "he", seed=cfg["seed"])
        h = train(m, OPTIMIZERS[opt](lr=lr), Ztr2, ytr2, Zva, yva, sc["epochs"], bs, seed=cfg["seed"])
        R["optimizers"][name] = {"final_train_loss": h["train_loss"][-1], "val_acc": h["val_acc"][-1],
                                 "test_acc": accuracy(m, Zte, yte), "lr": lr, "batch_size": bs or "full"}
        ax[0].plot(h["train_loss"], label=name)
        ax[1].plot(h["val_acc"], label=name)
    ax[0].set(title="Training loss", xlabel="epoch", yscale="log"); ax[1].set(title="Validation accuracy", xlabel="epoch")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.savefig(fig_dir / "optimizers.png", dpi=120); plt.close(fig)

    # ---- initialisation ablation (+ activation statistics per layer)
    R["initialization"] = {}
    for init in ("zeros", "normal", "large", "xavier", "he"):
        m = MLP(Ztr.shape[1], sc["hidden"], "tanh", init, seed=cfg["seed"])
        stds = [float(a.std()) for a in m.hidden_activations(Ztr2[:500])]
        h = train(m, OPTIMIZERS["momentum"](lr=sc["lr"]), Ztr2, ytr2, Zva, yva, sc["epochs"], sc["batch_size"])
        R["initialization"][init] = {"initial_activation_std_per_layer": stds, "val_acc": h["val_acc"][-1]}

    # ---- regularisation / normalisation / augmentation ablation, on a small train subset to expose overfitting
    small = min(len(Ztr2), 400)
    big = (256, 128)
    variants = {"baseline": {}, "L2": {"l2": 1e-2}, "dropout": {"dropout": 0.5},
                "batchnorm": {"batchnorm": True}, "augmentation": {"_aug": True},
                "all": {"l2": 1e-3, "dropout": 0.3, "batchnorm": True, "_aug": True}}
    R["regularization"] = {}
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, kw in variants.items():
        kw = dict(kw)
        aug = make_augment(side) if kw.pop("_aug", False) else None
        m = MLP(Ztr.shape[1], big, "relu", "he", seed=cfg["seed"], **kw)
        h = train(m, OPTIMIZERS["adam"](lr=1e-3), Ztr2[:small], ytr2[:small], Zva, yva,
                  sc["epochs"] * 2, 32, augment=aug)
        R["regularization"][name] = {"train_acc": h["train_acc"][-1], "val_acc": h["val_acc"][-1],
                                     "generalization_gap": h["train_acc"][-1] - h["val_acc"][-1]}
        ax.plot(h["val_loss"], label=name)
    ax.set(title=f"Validation loss, {small} training patches (overfitting study)", xlabel="epoch")
    ax.legend(); ax.grid(alpha=.3)
    fig.savefig(fig_dir / "regularization.png", dpi=120); plt.close(fig)

    # ---- hyperparameter grid (parameters are learned; these are chosen)
    R["hyperparameter_grid"] = []
    for lr in (sc["lr"] / 5, sc["lr"], sc["lr"] * 4):
        for hidden in ((16,), tuple(sc["hidden"]), (128, 64)):
            m = MLP(Ztr.shape[1], hidden, "relu", "he", seed=cfg["seed"])
            h = train(m, OPTIMIZERS["momentum"](lr=lr), Ztr2, ytr2, Zva, yva, max(3, sc["epochs"] // 2), sc["batch_size"])
            R["hyperparameter_grid"].append({"lr": lr, "hidden": list(hidden), "n_parameters": m.n_params(),
                                             "val_acc": h["val_acc"][-1]})
    best = max(R["hyperparameter_grid"], key=lambda r: r["val_acc"])
    final = MLP(Ztr.shape[1], best["hidden"], "relu", "he", batchnorm=True, seed=cfg["seed"])
    train(final, OPTIMIZERS["momentum"](lr=best["lr"]), Ztr, ytr, Zte[:1], yte[:1], sc["epochs"], sc["batch_size"])
    R["best_mlp"] = {"hyperparameters": final.hyperparams | {"lr": best["lr"]}, "n_parameters": final.n_params(),
                     "test_acc": accuracy(final, Zte, yte)}
    np.savez(out / "scratch_mlp_weights.npz", **final.params)

    # ---- Unit III learning rules
    Xc = Ztr2 - Ztr2.mean(0)
    Xc = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True).mean())
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    _, heb_norm = LR.hebbian(Xc, epochs=5, lr=1e-2)
    w_oja, oja_norm = LR.oja(Xc, epochs=10, lr=1e-2)
    W_gha = LR.sanger(Xc, n_components=4, epochs=10, lr=5e-3)
    W_comp, assign, qerr = LR.competitive(Ztr2, k=4, epochs=10)
    w_d, b_d, d_mse = LR.delta_rule(Ztr2, ytr2, epochs=15, lr=1e-3)
    delta_acc = float((((Zte @ w_d + b_d) > 0).astype(float) == yte).mean())
    R["learning_rules"] = {
        "hebbian_weight_norm_per_epoch": heb_norm,
        "oja_weight_norm_per_epoch": oja_norm,
        "oja_cosine_with_svd_pc1": LR.cosine(w_oja, Vt[0]),
        "sanger_cosine_with_svd_pcs": [LR.cosine(W_gha[i], Vt[i]) for i in range(4)],
        "competitive_quantization_error": qerr,
        "competitive_cluster_purity": LR.cluster_purity(assign, ytr2),
        "delta_rule_mse": d_mse, "delta_rule_test_acc": delta_acc,
        "mlp_backprop_test_acc": R["best_mlp"]["test_acc"],
    }
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(heb_norm, "o-", label="Hebbian ||w||"); ax[0].plot(oja_norm, "s-", label="Oja ||w||")
    ax[0].set(yscale="log", title="Plain Hebb diverges, Oja self-normalises", xlabel="epoch"); ax[0].legend()
    ax[1].imshow(np.concatenate([w_oja.reshape(side, side), Vt[0].reshape(side, side) * np.sign(w_oja @ Vt[0])], 1), cmap="RdBu")
    ax[1].set_title(f"Oja weight vs SVD PC1 (cos={R['learning_rules']['oja_cosine_with_svd_pc1']:.3f})"); ax[1].axis("off")
    ax[2].imshow(np.concatenate([w.reshape(side, side) for w in W_comp], 1), cmap="gray")
    ax[2].set_title(f"Competitive prototypes (purity {R['learning_rules']['competitive_cluster_purity']:.2f})"); ax[2].axis("off")
    fig.tight_layout(); fig.savefig(fig_dir / "learning_rules.png", dpi=120); plt.close(fig)

    # ---- Boltzmann learning (RBM) + features for a supervised read-out
    V = (Ftr - Ftr.min()) / (Ftr.max() - Ftr.min() + 1e-9)
    Vte = np.clip((Fte - Ftr.min()) / (Ftr.max() - Ftr.min() + 1e-9), 0, 1)
    rbm = RBM(V.shape[1], sc["rbm_hidden"], seed=cfg["seed"])
    rh = rbm.fit(V, epochs=sc["rbm_epochs"], lr=0.05)
    read = SigmoidNeuron(sc["rbm_hidden"], lr=0.5)
    read.fit(rbm.transform(V), ytr, epochs=200)
    R["boltzmann_rbm"] = {**rh, "readout_test_acc_on_rbm_features":
                          float(((read.predict_proba(rbm.transform(Vte)) > .5) == yte).mean())}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(rh["recon_error"], "o-"); ax[0].set(title="RBM CD-1 reconstruction error", xlabel="epoch")
    ax[1].imshow(np.concatenate([rbm.W[:, i].reshape(side, side) for i in range(min(10, sc["rbm_hidden"]))], 1), cmap="RdBu")
    ax[1].set_title("RBM hidden-unit receptive fields"); ax[1].axis("off")
    fig.tight_layout(); fig.savefig(fig_dir / "rbm.png", dpi=120); plt.close(fig)

    # ---- association: Hopfield recall of the mean occupied / vacant prototypes
    protos = np.sign(np.stack([Ztr[ytr == 0].mean(0), Ztr[ytr == 1].mean(0)]) + 1e-9)
    hop = LR.Hopfield(protos.shape[1]); hop.store(protos)
    rng = np.random.default_rng(0)
    noisy = protos[1].copy(); flip = rng.random(len(noisy)) < 0.25; noisy[flip] *= -1
    rec, energies = hop.recall(noisy)
    R["hopfield_association"] = {"bits_flipped": int(flip.sum()), "recovered_fraction": float((rec == protos[1]).mean()),
                                 "energy_trace": energies}

    save_json(R, out / "results.json")
    log.info("scratch experiments done -> %s (best MLP test acc %.3f)", out, R["best_mlp"]["test_acc"])
    return R
