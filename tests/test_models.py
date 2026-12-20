import pytest
import torch
import torch.nn.functional as F

from omi_ecg.models.classifier import BACKBONES, HEADS, build_model, load_weights
from omi_ecg.models.heads import BinaryHead, CategoricalHead, OrdinalHead, use_balanced_class_weights
from omi_ecg.models.losses import binary_focal_loss, categorical_focal_loss, coral_focal_loss
from omi_ecg.training.optimizers import orthogonalise

SMALL = {"ecgfounder": {"base_filters": 16, "filters": [16, 32], "blocks": [1, 2], "kernel_size": 8},
         "inceptiontime": {"depth": 4, "n_filters": 4, "bottleneck_size": 4, "kernel_size": 9}}


@pytest.mark.parametrize("head", HEADS)
@pytest.mark.parametrize("backbone", BACKBONES)
@pytest.mark.parametrize("n_leads", [1, 12])
def test_probabilities_are_valid_for_every_combination(backbone, head, n_leads):
    model = build_model({"name": backbone, **SMALL[backbone]}, {"name": head}, n_leads).eval()
    logits = model(torch.randn(3, n_leads, 1000))
    probabilities = model.head.probabilities(logits)
    assert probabilities.shape == (3, 2 if head == "binary" else 3)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(3))
    assert torch.isfinite(model.head.loss(logits, torch.tensor([0, 1, 2])))


@pytest.mark.parametrize("head", HEADS)
def test_loss_is_lowest_for_the_right_class(head):
    """Guards against the earlier categorical scripts, where every label became class 0."""
    layer = HEADS[head](4)
    confident = {"binary": [[-9.0], [-9.0], [9.0]], "categorical": [[9.0, 0, 0], [0, 9.0, 0], [0, 0, 9.0]],
                 "ordinal": [[-9.0, -9.0], [9.0, -9.0], [9.0, 9.0]]}[head]
    classes = torch.tensor([0, 1, 2])
    right = layer.loss(torch.tensor(confident), classes)
    wrong = layer.loss(torch.tensor(confident), torch.tensor([2, 2, 0]))
    assert right < 0.01 < wrong


def test_default_losses_are_the_standard_losses():
    torch.manual_seed(0)
    classes, omi = torch.randint(0, 3, (50,)), torch.randint(0, 2, (50,)).float()
    logits = torch.randn(50, 3)
    torch.testing.assert_close(categorical_focal_loss(logits, classes), F.cross_entropy(logits, classes))
    torch.testing.assert_close(binary_focal_loss(logits[:, 0], omi),
                               F.binary_cross_entropy_with_logits(logits[:, 0], omi))
    levels = (classes.unsqueeze(1) > torch.arange(2)).float()
    per_threshold = F.binary_cross_entropy_with_logits(logits[:, :2], levels, reduction="none")
    torch.testing.assert_close(coral_focal_loss(logits[:, :2], levels), per_threshold.sum(dim=1).mean())


def test_class_weights_give_the_standard_weighted_losses():
    torch.manual_seed(0)
    classes, logits = torch.randint(0, 3, (50,)), torch.randn(50, 3)
    weights = [0.5, 2.0, 4.0]
    torch.testing.assert_close(categorical_focal_loss(logits, classes, class_weights=weights),
                               F.cross_entropy(logits, classes, weight=torch.tensor(weights)))
    omi = (classes == 2).float()
    per_ecg = torch.tensor(weights[:2])[omi.long()]
    expected = F.binary_cross_entropy_with_logits(logits[:, 0], omi, weight=per_ecg, reduction="sum") / per_ecg.sum()
    torch.testing.assert_close(binary_focal_loss(logits[:, 0], omi, class_weights=weights[:2]), expected)
    with pytest.raises(ValueError, match="not both"):
        binary_focal_loss(logits[:, 0], omi, alpha=0.7, class_weights=weights[:2])


def test_balanced_class_weights_are_inverse_to_the_prevalence():
    classes = [0] * 60 + [1] * 30 + [2] * 10
    categorical = CategoricalHead(4, class_weights="balanced")
    assert use_balanced_class_weights(categorical, classes) == pytest.approx([100 / 180, 100 / 90, 100 / 30])
    binary = BinaryHead(4, class_weights="balanced")  # not OMI: 90, OMI: 10
    assert use_balanced_class_weights(binary, classes) == pytest.approx([100 / 180, 100 / 20])
    assert torch.isfinite(binary.loss(torch.randn(3, 1), torch.tensor([0, 1, 2])))
    assert use_balanced_class_weights(CategoricalHead(4), classes) is None
    unresolved = CategoricalHead(4, class_weights="balanced")
    with pytest.raises(ValueError, match="training classes"):
        unresolved.loss(torch.randn(3, 3), torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="Cannot balance"):
        use_balanced_class_weights(CategoricalHead(4, class_weights="balanced"), [0, 1, 1])
    with pytest.raises(ValueError, match="only for the binary and categorical"):
        use_balanced_class_weights(OrdinalHead(4, class_weights="balanced"), classes)


def test_focal_loss_gradient_is_finite_for_confident_predictions():
    logits = torch.tensor([40.0, -40.0], requires_grad=True)
    binary_focal_loss(logits, torch.tensor([1.0, 0.0]), gamma_positive=0.5, gamma_negative=0.5).backward()
    assert torch.isfinite(logits.grad).all()


def test_ordinal_probabilities():
    """P(class > 0) = 0.9 and P(class > 1) = 0.3 give the class probabilities 0.1, 0.6 and 0.3."""
    logits = torch.logit(torch.tensor([[0.9, 0.3]]))
    torch.testing.assert_close(OrdinalHead(4).probabilities(logits), torch.tensor([[0.1, 0.6, 0.3]]))


def test_weights_from_before_the_restructuring_can_be_loaded(tmp_path):
    config = {"name": "ecgfounder", **SMALL["ecgfounder"]}
    model = build_model(config, {"name": "ordinal"}).eval()
    old = {key.removeprefix("backbone."): value for key, value in model.state_dict().items() if "backbone" in key}
    old |= {"dense.coral_weights.weight": model.head.linear.weight, "dense.weight": model.head.linear.weight,
            "dense.coral_bias": model.head.thresholds, "dense.bias": model.head.thresholds}
    torch.save(old, tmp_path / "final_model.pth")
    loaded = load_weights(build_model(config, {"name": "ordinal"}), tmp_path / "final_model.pth").eval()
    ecgs = torch.randn(2, 12, 1000)
    torch.testing.assert_close(loaded(ecgs), model(ecgs))


def test_missing_or_wrong_pretrained_weights_are_an_error(tmp_path):
    config = {"name": "ecgfounder", **SMALL["ecgfounder"]}
    with pytest.raises(FileNotFoundError):
        build_model({**config, "pretrained": str(tmp_path / "absent.pth")}, {"name": "binary"})
    torch.save({"state_dict": {"other.weight": torch.zeros(1)}}, tmp_path / "wrong.pth")
    with pytest.raises(RuntimeError):
        build_model({**config, "pretrained": str(tmp_path / "wrong.pth")}, {"name": "binary"})


@pytest.mark.parametrize("shape", [(8, 30), (30, 8)])
def test_orthogonalise(shape):
    singular_values = torch.linalg.svdvals(orthogonalise(torch.randn(shape)).float())
    assert singular_values.min() > 0.5 and singular_values.max() < 1.5
