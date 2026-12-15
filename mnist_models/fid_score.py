from __future__ import annotations

import json
import os
from pathlib import Path
from random import shuffle
from typing import List, Tuple

import numpy as np
# from mvae.datasets.vector_to_torch import train_loader
import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import mlflow
from pytorch_fid.fid_score import compute_statistics_of_path
from pytorch_fid.inception import InceptionV3
from scipy import linalg

from pythae.models import DVAE, FCDVAE, VAE, DVAEConfig, FCDVAEConfig, VAEConfig
from pythae.trainers.trainer_utils import set_seed
from sklearn import mixture

def get_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def find_mnist_model_dirs(mnist_models_root: Path) -> List[Path]:
    """Find all MNIST model directories."""

    model_dirs: List[Path] = []
    for p in mnist_models_root.glob("*_model_mnist_*"):
        if p.is_dir():
          for f in p.iterdir():
           if f.is_dir()  and (f / "final_model" / "model.pt").is_file():
            model_dirs.append(f / "final_model")

    return model_dirs


def load_model_from_dir(model_dir: Path) -> DVAE:
    """Load a FCDVAE, DVAE or VAE instance from a "final_model" directory."""

    config_path = model_dir / "model_config.json"
    model_path = model_dir / "model.pt"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model_config.json at {config_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model.pt at {model_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    cfg_dict = {k: v for k, v in cfg_dict.items() if k != "name"}

    if "fcdvae" in str(model_dir):
        config = FCDVAEConfig(**cfg_dict)
        model = FCDVAE(model_config=config)
    elif "dvae" in str(model_dir):
        config = DVAEConfig(**cfg_dict)
        model = DVAE(model_config=config)
    else:
        config = VAEConfig(**cfg_dict)
        model = VAE(model_config=config)

    state_dict = torch.load(model_path, map_location="cpu")
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()
    return model


def prepare_mnist_data(project_root: Path) -> tuple[DataLoader]:
    """Return a DataLoader over the MNIST test set.

    Images are tensors in [0,1] with shape [1, 28, 28].
    """

    data_root = project_root / "data"
    transform = transforms.ToTensor()

    print(str(data_root))
    train_dataset = datasets.MNIST(
        root=str(data_root),
        train=True,
        download=True,
        transform=transform,
    )

    eval_dataset = datasets.MNIST(
        root=str(data_root),
        train=False,
        download=True,
        transform=transform,
    )

    train_data_loader = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=0)
    eval_data_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False, num_workers=0)
    return train_data_loader, eval_data_loader




def setup_mlflow(mlflow_db_path: Path, experiment_name: str = "MNIST-Models") -> None:
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db_path}")
    mlflow.set_experiment(experiment_name)


def evaluate_model(model_dir: Path, project_root: Path, eval_gt_dir, num_gt, eval_data_loader: DataLoader, train_data_loader: DataLoader) -> None:
    """Evaluate one DVAE MNIST model and log metrics to mlflow."""

    model = load_model_from_dir(model_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # Prepare data & directories
    recon_img_dir = model_dir / "recon_img"
    sampled_img_dir = model_dir / "sampled_img"
    interp_img_dir = model_dir / "interp_img"
    Path(recon_img_dir).mkdir(exist_ok=True)
    Path(sampled_img_dir).mkdir(exist_ok=True)
    Path(interp_img_dir).mkdir(exist_ok=True)


    metrics = {}

    # save recon images and compute fid
    save_recon_images(model, eval_data_loader, recon_img_dir, device)
    recon_fid = compute_fid_on_datasets(recon_img_dir, eval_gt_dir)
    metrics.update({"recon_fid": recon_fid})

    # save random samples and compute fid
    train_latent_feats = generate_latent_features(train_data_loader, model, device)
    save_sampling_eval_images(train_latent_feats, num_gt, model, sampled_img_dir, device)
    sample_fid = compute_fid_on_datasets(sampled_img_dir,eval_gt_dir)
    metrics.update({"sample_fid": sample_fid})

    # save interp images and compute fid
    val_latent_feats = generate_latent_features(eval_data_loader, model, device)
    save_interp_eval_images(val_latent_feats, num_gt, model, interp_img_dir)
    interp_fid = compute_fid_on_datasets(interp_img_dir, eval_gt_dir)
    metrics.update({"interp_fid": interp_fid})

    print("FID ** Reconstruction / Random sample / Interpolation ** FID ")
    print(metrics)

    model = load_model_from_dir(model_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Log to mlflow
    mlflow_db_path = project_root / "results/mlflow.db"
    setup_mlflow(mlflow_db_path)

    run_name = f"metrics_{model_dir.parent.name}"
    with mlflow.start_run(run_name=run_name):
        mlflow.log_param("model_dir", str(model_dir))
        mlflow.log_param("latent_dim", model.model_config.latent_dim)
        mlflow.log_param("reconstruction_loss", model.model_config.reconstruction_loss)
        mlflow.log_param("num_images", num_gt)

        mlflow.log_metric("Recon FID", metrics["recon_fid"])
        mlflow.log_metric("Sample FID", metrics["sample_fid"])
        mlflow.log_metric("Interpolated FID", metrics["interp_fid"])

@torch.no_grad()
def save_recon_images(model, val_dataloader: DataLoader, dir, device):
    """
    Saves the reconstructed images from the validation dataset.
    """
    val_dataloader = iter(val_dataloader)
    for i in range(len(val_dataloader)):
        val_input, _ = next(val_dataloader)
        val_input = val_input.to(device)
        assert val_input.shape[0] == 1
        
        recon = model.decoder((model.encoder(val_input).embedding)).reconstruction
        
        #TODO: correct directory
        vutils.save_image(
            recon,
            os.path.join(dir,f"recons_img_{i}.png"),
            normalize=True,
        )


@torch.no_grad()
def generate_latent_features(dataloader, model, device):
    latent_feats = []

    dataloader = iter(dataloader)
    for batch in dataloader:
        input, _ = batch
        z = model.encoder(input.to(device)).embedding  # [B, D]
        latent_feats.append(z)

    return torch.cat(latent_feats, dim=0)

@torch.no_grad()
def save_sampling_eval_images(latent_feats, num_images, model, dir, device):
    # fit GMM
    gmm = mixture.GaussianMixture(
        n_components=10, covariance_type="full", max_iter=2000, verbose=2, tol=1e-3
    )
    gmm.fit(latent_feats.cpu())

    # sample and decode
    latent_samples = gmm.sample(num_images)[0]
    #TODO: device
    latent_samples = torch.tensor(
        latent_samples, device=device, dtype=torch.float
    )

    # split samples into batches so they fit in GPU memory
    split_latent_samples = torch.split(latent_samples, 64, dim=0)
    decoded_images = []
    for batch in split_latent_samples:
        decoded_images.append(model.decoder(batch).reconstruction)
    decoded_images = torch.cat(decoded_images, dim=0)

    #TODO: directory
    for i in range(decoded_images.shape[0]):
        vutils.save_image(
            decoded_images[i, :, :, :],
            os.path.join(dir,f"random_sample_img_{i}.png"),
            normalize=True,
        )

@torch.no_grad()
def save_interp_eval_images(latent_feats, num_images, model, dir ,method="linear"):
    for i in range(num_images):
        # take random feature pair and interpolate
        pair_idxs = np.random.choice(list(range(latent_feats.shape[0])), 2)

        if method == "linear":
            interp_feats = (
                latent_feats[pair_idxs[0], :] + latent_feats[pair_idxs[1], :]
            ) / 2.0
        # elif method == "spherical":
        #     interp_feats = slerpolate(
        #         latent_feats[pair_idxs[0], :],
        #         latent_feats[pair_idxs[1], :],
        #         3,
        #     )  # interpolate with 3 pts, output shape [num_pts, feat_dim]
        #     interp_feats = interp_feats[1, :]  # take middle point
        else:
            raise ValueError(f"Invalid interpolation method {method}")

        # decode interpolated features
        interp_image = model.decoder(interp_feats.unsqueeze(0)).reconstruction

        vutils.save_image(
            interp_image,
            os.path.join(dir,f"interp_img_{i}.png",
            ),
            normalize=True,
        )

def compute_fid_on_datasets(path1: Path, path2: Path) -> float:
    """
    Computes FID metric between two datasets in path1 and path2.
    """
    size1 = len([n for n in os.listdir(path1) if os.path.isfile(os.path.join(path1, n))])
    size2 = len([n for n in os.listdir(path2) if os.path.isfile(os.path.join(path2, n))])
    assert (
        size1 == size2
    ), f"The sizes of FID computation datasets do not match: {size1} =/= {size2}"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dims = 2048
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[dims]]).to(device)

    # pytorch_fid expects string paths (it calls path.endswith('.npz'))
    m1, s1 = compute_statistics_of_path(str(path1), inception, 50, dims, device)
    m2, s2 = compute_statistics_of_path(str(path2), inception, 50, dims, device)
    return float(calculate_frechet_distance(m1, s1, m2, s2))


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps: float = 1e-6) -> float:
    """
    Frechet distance between N(mu1, sigma1) and N(mu2, sigma2):
        d^2 = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2)).

    Same computation as pytorch_fid.fid_score.calculate_frechet_distance, but
    without the `disp` argument of scipy.linalg.sqrtm, which newer SciPy
    versions no longer accept.
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Covariances have different dimensions"

    diff = mu1 - mu2

    # Product might be almost singular
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        print(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

def save_eval_gt_images(eval_gt_dir: Path, test_loader: DataLoader, max_images: int | None = None) -> int:
    """Save MNIST test images as ground truth PNGs for FID/metrics.

    Returns the number of images written.
    """

    eval_gt_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for idx, (img, _) in enumerate(test_loader):
        if max_images is not None and count >= max_images:
            break

        out_path = eval_gt_dir / f"gt_img_{idx}.png"
        vutils.save_image(img, str(out_path), normalize=True)
        count += 1

    return count





def main() -> None:
    set_seed(42)

    project_root = get_project_root()
    mnist_models_root = project_root / "mnist_models/results"

    model_dirs = find_mnist_model_dirs(mnist_models_root)
    if not model_dirs:
        print("No *_model_mnist_* model directories with final_model/model.pt found.")
        return

    print("Found model directories:")
    for d in model_dirs:
        print(" -", d)
    
    train_loader, eval_loader = prepare_mnist_data(project_root / "mnist_models")
    eval_gt_dir = project_root / "mnist_models/eval_gt"
    max_images = None
    num_gt = save_eval_gt_images(eval_gt_dir, eval_loader, max_images=max_images)
    print(num_gt)
    for model_dir in model_dirs:
        print(f"\nEvaluating model in: {model_dir}")
        # try:
        evaluate_model(model_dir, project_root, eval_gt_dir, num_gt, eval_loader, train_loader)
        # except Exception as e:
        #     print(f"[ERROR] Evaluation failed for {model_dir}: {e}")


if __name__ == "__main__":
    main()
