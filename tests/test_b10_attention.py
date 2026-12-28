import copy

import pytest
import torch
from torch import nn

from models.baseline8 import GroupTemporalClassifier, PersonTemporalLSTM, temporal_crop_unpack
from models.baseline10_common import load_b8, set_trainable
from models.baseline10a import PlayerAttentionClassifier
from models.baseline10b import TemporalAttentionClassifier
from models.baseline10c import AttentionPooling, AttentionPoolingClassifier
from src.data.base_dataset import collate_fn
from utils.cache_features import _normalize, _Views, collate_features

T, P, D = 9, 6, 2048
MODELS = {
    "a": (PlayerAttentionClassifier, {"dim": 16}),
    "b": (TemporalAttentionClassifier, {}),
    "c": (AttentionPoolingClassifier, {"dim": 16}),
}

BLOCKS = {"a": "player_attention", "b": "temporal_attention", "c": "attention_pooling"}


@pytest.fixture(scope="module")
def person():
    torch.manual_seed(0)
    return PersonTemporalLSTM(lstm_hidden=16, pretrained_backbone=False)


def _model(person, variant):
    model_cls, attention = MODELS[variant]
    return model_cls(person, attention=attention, lstm2_hidden=32, hidden_dim=16)


def _batch(b=3):
    masks = torch.ones(b, P, dtype=torch.bool)
    masks[0, 4:] = False
    teams = torch.tensor([0, 1, 0, 1, 0, 1]).repeat(b, 1).masked_fill(~masks, -1)
    return torch.randn(b, T, P, D), masks, teams


def test_b8_crops_and_features_agree(person):
    model = GroupTemporalClassifier(person, lstm2_hidden=32, pool="concat", hidden_dim=16).eval()
    crops = torch.randn(1, 2, 2, 3, 64, 64)
    feats = model.person.feature_extractor(crops)
    assert torch.equal(
        model.person.forward_player_sequences(crops),
        model.person.forward_player_sequences(feats),
    )


@pytest.mark.parametrize("variant", "abc")
def test_padding_is_ignored(person, variant):
    model = _model(person, variant).eval()
    if variant == "a":
        nn.init.normal_(model.player_attention.up.weight)  # leave the identity init
    feats, masks, teams = _batch()
    changed = feats.clone()
    changed[0, :, 4:] = 100.0
    torch.testing.assert_close(model(feats, masks, teams), model(changed, masks, teams))


@pytest.mark.parametrize("variant", "abc")
def test_empty_team_and_empty_clip_are_finite(person, variant):
    model = _model(person, variant)
    feats, masks, teams = _batch()
    teams[1] = 0                       # clip 1 has no right team
    masks[2], teams[2] = False, -1     # clip 2 has no players
    out = model(feats, masks, teams)
    out.sum().backward()
    assert out.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_untrained_player_attention_matches_b8(person):
    model = _model(person, "a").eval()
    b8 = GroupTemporalClassifier(person, lstm2_hidden=32, pool="concat", hidden_dim=16).eval()
    b8.load_state_dict(model.state_dict(), strict=False)
    batch = _batch()
    torch.testing.assert_close(model(*batch), b8(*batch))


def test_pooling_weights_sum_to_one():
    feats, masks, _ = _batch()
    masks[1] = False
    w = AttentionPooling(D, 16).weights(feats, masks)
    assert (w[0, :, 4:] == 0).all() and (w[1] == 0).all()
    torch.testing.assert_close(w[[0, 2]].sum(dim=2), torch.ones(2, T, 2))


@pytest.mark.parametrize("variant", "abc")
def test_train_step_and_reload(person, variant):
    model = _model(person, variant).train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    batch = _batch(4)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-2)
    for _ in range(2):  # variant a's zero-init projection needs one step to open
        opt.zero_grad()
        nn.functional.cross_entropy(model(*batch), torch.arange(4)).backward()
        opt.step()
    state = model.state_dict()
    block = BLOCKS[variant]
    for name, _ in model.named_parameters():
        moved = not torch.equal(before[name], state[name])
        if name.startswith("person."):
            assert not moved, name
        elif name.startswith(block):
            assert moved, name
    reloaded = _model(person, variant)
    reloaded.load_state_dict(state)
    torch.testing.assert_close(model.eval()(*batch), reloaded.eval()(*batch))


def test_collate_matches_image_loader():
    items = [(torch.randn(T, p, 3, 4, 4), torch.zeros(k, dtype=torch.long), i, torch.arange(k) % 2)
             for i, (p, k) in enumerate([(5, 5), (6, 4)])]
    _, _, labels, masks, teams = collate_fn(items)
    out = collate_features([(torch.randn(T, c.shape[1], 8), g, t) for c, _, g, t in items])
    assert out[0].shape == (2, T, 6, 8) and out[1] is None
    inputs, target = temporal_crop_unpack(out)  # B8's unpacker takes the cached batch as is
    assert inputs[0] is out[0] and target is out[2]
    for ours, theirs in zip(out[2:], (labels, masks, teams)):
        assert torch.equal(ours, theirs)


def test_uint8_views_match_the_pipeline():
    import numpy as np
    from PIL import Image
    from torchvision import transforms as tf

    pipe = tf.Compose([tf.Resize([32, 32]), tf.ToTensor(), tf.Normalize([.5, .4, .3], [.2, .2, .2])])
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (50, 20, 3), dtype=np.uint8))
    views = _Views(pipe, 2)
    x = torch.cat([views(img), torch.zeros(1, 3, 32, 32, dtype=torch.uint8)])
    out = _normalize(x, views.mean, views.std)
    torch.testing.assert_close(out[0], pipe(img))
    assert (out[2] == 0).all()


def _from_b8(person, variant):
    """A variant loaded with a B8 whose weights differ from its own."""
    torch.manual_seed(1)
    b8 = GroupTemporalClassifier(
        PersonTemporalLSTM(lstm_hidden=16, pretrained_backbone=False),
        lstm2_hidden=32, pool="concat", hidden_dim=16,
    ).eval()
    model = _model(copy.deepcopy(person), variant)
    return model, b8, load_b8(model, b8.state_dict())


@pytest.mark.parametrize("variant", "abc")
def test_load_b8_copies_every_shared_weight(person, variant):
    model, b8, (attention, b8_params) = _from_b8(person, variant)
    state, block = model.state_dict(), BLOCKS[variant]
    for name, value in b8.state_dict().items():
        if name in state:
            assert torch.equal(state[name], value), name
    names = {id(p): n for n, p in model.named_parameters()}
    assert all(names[id(p)].startswith(block) for p in attention)
    frozen = {n for n in names.values() if n.startswith(("person.extractor.", "person.action_head."))}
    assert len(attention) + len(b8_params) + len(frozen) == len(names)
    if variant == "a":  # identity at init: exactly the trained B8
        batch = _batch()
        torch.testing.assert_close(model.eval()(*batch), b8(*batch))


@pytest.mark.parametrize("variant", "abc")
def test_load_b8_rejects_an_incomplete_checkpoint(person, variant):
    model, b8, _ = _from_b8(person, variant)
    state = b8.state_dict()
    del state["classifier.1.weight"]
    with pytest.raises(ValueError):
        load_b8(model, state)


@pytest.mark.parametrize("variant", "abc")
def test_warmup_then_finetune_move_the_right_weights(person, variant):
    model, _, (attention, b8_params) = _from_b8(person, variant)
    batch, block = _batch(4), BLOCKS[variant]

    def moved(groups):
        before = {k: v.clone() for k, v in model.state_dict().items()}
        opt = torch.optim.AdamW(groups, lr=1e-2)
        model.train()
        for _ in range(3):
            opt.zero_grad()
            nn.functional.cross_entropy(model(*batch), torch.arange(4)).backward()
            opt.step()
        return {k for k, v in model.state_dict().items() if not torch.equal(before[k], v)}

    params = {n for n, _ in model.named_parameters()}
    attention_names = {n for n in params if n.startswith(block)}
    never = {n for n in params if n.startswith(("person.extractor.", "person.action_head."))}

    set_trainable(b8_params, False)
    assert moved([{"params": attention}]) == attention_names
    set_trainable(b8_params, True)
    # Equality also rules out buffers, i.e. BatchNorm statistics.
    assert moved([{"params": b8_params}, {"params": attention}]) == params - never
