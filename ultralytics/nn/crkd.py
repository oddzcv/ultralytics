# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Cross-Resolution Knowledge Distillation (CRKD) for YOLO26-Seg (2H x 2H Teacher -> H x H Student)."""

from __future__ import annotations

from copy import copy
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.nn.distill_model import DistillationModel
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.ops import crop_mask
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import copy_attr, unwrap_model


class CRKDDistillationModel(DistillationModel):
    """Cross-resolution distillation wrapper: frozen 2H x 2H teacher -> trainable H x H student."""

    def __init__(
        self,
        teacher_model: str | Path | nn.Module,
        student_model: nn.Module,
        lambda_feat: float = 1.0,
        lambda_proto: float = 5.0,
        lambda_score: float = 0.5,
    ):
        """Initialize CRKD with student P2/P3/P4 -> teacher P3/P4/P5 1x1 Conv adapters and frozen teacher."""
        nn.Module.__init__(self)
        ch = student_model.yaml.get("channels", 3)
        if isinstance(teacher_model, (str, Path)):
            teacher_model = load_checkpoint(teacher_model)[0]
        device = next(student_model.parameters()).device
        self.teacher_model = teacher_model.to(device)
        self._freeze_teacher()
        self.student_model = student_model

        # Table 2 alignment: Student (H x H) [P2=2, P3=16, P4=19] <-> Teacher (2H x 2H) [P3=16, P4=19, P5=22]
        self.feats_idx = [2, 16, 19]
        self.teacher_feats_idx = [16, 19, 22]
        self.lambda_feat = float(lambda_feat)
        self.lambda_proto = float(lambda_proto)
        self.lambda_score = float(lambda_score)

        self._teacher_feats: dict[int, torch.Tensor] = {}
        self._student_feats: dict[int, torch.Tensor] = {}
        self._teacher_hooks: list = []
        self._student_hooks: list = []
        self._register_feature_hooks()

        imgsz = getattr(getattr(student_model, "args", None), "imgsz", 160)
        was_training = student_model.training
        student_model.eval()
        with torch.no_grad():
            self.teacher_model(torch.zeros(1, ch, imgsz * 2, imgsz * 2, device=device))
            student_model(torch.zeros(1, ch, imgsz, imgsz, device=device))
        student_model.train(was_training)

        projectors = []
        for i in range(len(self.feats_idx)):
            fs, ft = self._student_feats[i], self._teacher_feats[i]
            assert fs.shape[-2:] == ft.shape[-2:], f"CRKD spatial mismatch at pair {i}: {fs.shape[-2:]} vs {ft.shape[-2:]}"
            projectors.append(nn.Conv2d(fs.shape[1], ft.shape[1], kernel_size=1))
        self.projector = nn.ModuleList(projectors).to(device)
        self._teacher_feats.clear()
        self._student_feats.clear()

        copy_attr(self, student_model)

    def _downsample_student_batch(self, batch: dict, h_s: int, w_s: int) -> dict:
        """Build student batch with H x H image and H/4 x W/4 masks matching student Proto26 resolution."""
        batch_s = dict(batch)
        batch_s["img"] = F.interpolate(
            batch["img"], size=(h_s, w_s), mode="bilinear", align_corners=False, antialias=True
        )
        mh, mw = h_s // 4, w_s // 4
        if "masks" in batch and batch["masks"].numel() and tuple(batch["masks"].shape[-2:]) != (mh, mw):
            batch_s["masks"] = F.interpolate(batch["masks"][None].float(), (mh, mw), mode="nearest")[0].to(
                batch["masks"].dtype
            )
        if "sem_masks" in batch and batch["sem_masks"].numel() and tuple(batch["sem_masks"].shape[-2:]) != (mh, mw):
            batch_s["sem_masks"] = F.interpolate(
                batch["sem_masks"].unsqueeze(1).float(), (mh, mw), mode="nearest"
            ).squeeze(1).to(batch["sem_masks"].dtype)
        return batch_s

    @staticmethod
    @torch.no_grad()
    def _match_o2o_gt(o2o_preds: dict[str, torch.Tensor], batch: dict, seg_loss_o2o) -> tuple | None:
        """Map each GT object to at most one one-to-one anchor using SegTaskAlignedAssigner."""
        if not batch["cls"].numel():
            return None
        pred_distri = o2o_preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = o2o_preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(o2o_preds["feats"], seg_loss_o2o.stride, 0.5)
        dtype, device = pred_scores.dtype, pred_scores.device
        bs = pred_scores.shape[0]
        imgsz = torch.tensor(o2o_preds["feats"][0].shape[2:], device=device, dtype=dtype) * seg_loss_o2o.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = seg_loss_o2o.preprocess(targets.to(device), bs, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = seg_loss_o2o.bbox_decode(anchor_points, pred_distri)

        batch_idx = batch["batch_idx"].view(-1).long().to(device)
        proto = (o2o_preds["proto"][0] if isinstance(o2o_preds["proto"], tuple) else o2o_preds["proto"]).detach()
        _, _, mh, mw = proto.shape
        n = torch.bincount(batch_idx, minlength=bs)
        masks = batch["masks"].to(device)
        if masks.numel() and masks.shape[-2:] != (mh, mw):
            masks = F.interpolate(masks[None].float(), (mh, mw), mode="nearest")[0]
        if seg_loss_o2o.overlap:
            gt_masks = masks[:, None] == torch.arange(1, int(n.max()) + 1, device=device)[:, None, None]
        else:
            gt_masks = masks.new_zeros(bs, int(n.max()), *masks.shape[1:])
            gt_masks[batch_idx, torch.arange(len(batch_idx), device=device) - (n.cumsum(0) - n)[batch_idx]] = masks
            gt_masks = gt_masks > 0.5

        mask_scale = (mh / (o2o_preds["feats"][0].shape[2] * seg_loss_o2o.stride[0])).expand(bs, 1)
        pd_coef = o2o_preds["mask_coefficient"].detach().permute(0, 2, 1)
        _, _, _, fg_mask, target_gt_idx = seg_loss_o2o.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
            pd_coef=pd_coef,
            mask_scale=mask_scale,
            proto=proto,
            gt_masks=gt_masks,
        )

        anc_for_gt = fg_mask.new_full((bs, gt_labels.shape[1]), -1, dtype=torch.long)
        b_pos, a_pos = fg_mask.nonzero(as_tuple=True)
        if b_pos.numel():
            anc_for_gt[b_pos, target_gt_idx[b_pos, a_pos]] = a_pos
        return anc_for_gt, gt_labels, gt_bboxes, imgsz

    def loss(self, batch: dict, preds=None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute YOLO26 loss plus CRKD feature, prototype-mask, and score distillation losses."""
        device = batch["img"].device
        zero = torch.zeros(1, device=device)
        if not self.training:
            if preds is None:
                preds = self.student_model(batch["img"])
            regular_loss, loss_items = self.student_model.loss(batch, preds)
            loss_items.update(feat_loss=zero.squeeze().detach(), proto_loss=zero.squeeze().detach(), score_loss=zero.squeeze().detach())
            return torch.cat([regular_loss, torch.zeros(3, device=device)]), loss_items

        self._teacher_feats.clear()
        self._student_feats.clear()

        img_t = batch["img"]
        bs, _, ht, wt = img_t.shape
        hs, ws = ht // 2, wt // 2
        batch_s = self._downsample_student_batch(batch, hs, ws)

        with torch.no_grad():
            out_t = self.teacher_model(img_t)
            preds_t = out_t[1] if isinstance(out_t, tuple) else out_t
        preds_s = self.student_model(batch_s["img"])
        regular_loss, loss_items = self.student_model.loss(batch_s, preds_s)

        # Eq. (12): Normalized MSE over the 3 cross-resolution feature pairs
        loss_feat = sum(
            F.mse_loss(self.projector[i](self._student_feats[i]).float(), self._teacher_feats[i].detach().float())
            for i in range(len(self.feats_idx))
        ) / len(self.feats_idx)

        # GT-based Instance Matching on the inference (one-to-one) head
        loss_proto = zero.squeeze()
        loss_score = zero.squeeze()
        s_o2o = preds_s["one2one"]
        t_o2o = preds_t["one2one"]
        seg_loss_o2o = self.student_model.criterion.one2one
        s_match = self._match_o2o_gt(s_o2o, batch_s, seg_loss_o2o)
        if s_match is not None:
            t_match = self._match_o2o_gt(t_o2o, batch, seg_loss_o2o)
            s_anc, gt_labels_s, gt_bboxes_s, imgsz_s = s_match
            t_anc, _, _, _ = t_match
            mb, mg = ((s_anc >= 0) & (t_anc >= 0)).nonzero(as_tuple=True)
            if mb.numel():
                a_s, a_t = s_anc[mb, mg], t_anc[mb, mg]
                cls_k = gt_labels_s[mb, mg, 0].long()

                # Read non-detached student proto from one2many; Segment26P2.forward detaches one2one['proto']
                proto_s_raw = preds_s["one2many"]["proto"]
                proto_s = proto_s_raw[0] if isinstance(proto_s_raw, tuple) else proto_s_raw
                proto_t_raw = t_o2o["proto"]
                proto_t = (proto_t_raw[0] if isinstance(proto_t_raw, tuple) else proto_t_raw).detach()

                c_s = s_o2o["mask_coefficient"].permute(0, 2, 1)[mb, a_s]
                c_t = t_o2o["mask_coefficient"].detach().permute(0, 2, 1)[mb, a_t]
                mask_s = torch.einsum("kn,knhw->khw", c_s.float(), proto_s[mb].float()).sigmoid()
                with torch.no_grad():
                    mask_t_hi = torch.einsum("kn,knhw->khw", c_t.float(), proto_t[mb].float()).sigmoid()
                    hp, wp = proto_s.shape[-2:]
                    mask_t = (
                        F.avg_pool2d(mask_t_hi.unsqueeze(1), 2, 2).squeeze(1)
                        if mask_t_hi.shape[-2:] == (hp * 2, wp * 2)
                        else F.adaptive_avg_pool2d(mask_t_hi.unsqueeze(1), (hp, wp)).squeeze(1)
                    )

                # Eq. (14): Prototype distillation inside GT bounding box B_g
                mxyxy = (gt_bboxes_s[mb, mg] / imgsz_s[[1, 0, 1, 0]]) * imgsz_s.new_tensor([wp, hp, wp, hp])
                box_mask = crop_mask(torch.ones_like(mask_s), mxyxy)
                loss_proto = (((mask_s - mask_t) ** 2 * box_mask).sum((1, 2)) / box_mask.sum((1, 2)).clamp_(min=1.0)).mean()

                # Eq. (15): Classification score distillation via BCE with logits
                logit_s = s_o2o["scores"].permute(0, 2, 1)[mb, a_s, cls_k].float()
                prob_t = t_o2o["scores"].detach().permute(0, 2, 1)[mb, a_t, cls_k].float().sigmoid()
                loss_score = F.binary_cross_entropy_with_logits(logit_s, prob_t)

        w_feat = self.lambda_feat * loss_feat
        w_proto = self.lambda_proto * loss_proto
        w_score = self.lambda_score * loss_score
        loss_items["feat_loss"] = w_feat.detach()
        loss_items["proto_loss"] = w_proto.detach()
        loss_items["score_loss"] = w_score.detach()
        crkd_vec = torch.stack([w_feat, w_proto, w_score]).to(regular_loss.dtype) * bs
        return torch.cat([regular_loss, crkd_vec]), loss_items


class CRKDSegmentationTrainer(SegmentationTrainer):
    """SegmentationTrainer loading 2H x 2H training images for synchronized CRKD while validating at H x H."""

    def __init__(
        self,
        cfg=DEFAULT_CFG,
        overrides: dict | None = None,
        _callbacks: dict | None = None,
        teacher_model: str | Path | nn.Module | None = None,
        lambda_feat: float = 1.0,
        lambda_proto: float = 5.0,
        lambda_score: float = 0.5,
    ):
        """Initialize CRKD trainer with teacher weights path/module and Eq. (16) loss weights."""
        if teacher_model is None:
            raise ValueError("CRKDSegmentationTrainer requires 'teacher_model'.")
        overrides = dict(overrides or {})
        overrides["compile"] = False  # hooks + cross-resolution dual forward run eagerly
        overrides["multi_scale"] = 0.0  # preserve exact 2x spatial alignment between teacher and student
        self.teacher_model = teacher_model
        self.lambda_feat = lambda_feat
        self.lambda_proto = lambda_proto
        self.lambda_score = lambda_score
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build 2H x 2H dataset for synchronized training and H x H dataset for validation."""
        args = copy(self.args)
        if mode == "train":
            args.imgsz = self.args.imgsz * 2
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        from ultralytics.data import build_yolo_dataset

        return build_yolo_dataset(args, img_path, batch, self.data, mode=mode, rect=mode == "val", stride=gs)

    def _close_dataloader_mosaic(self):
        """Disable mosaic while keeping 2H x 2H training resolution for teacher/student alignment."""
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("Closing dataloader mosaic (CRKD 2H x 2H)")
            hyp = copy(self.args)
            hyp.imgsz = self.args.imgsz * 2
            self.train_loader.dataset.close_mosaic(hyp=hyp)

    def _build_train_pipeline(self):
        """Wrap student model with CRKDDistillationModel before building optimizer and dataloaders."""
        if not isinstance(unwrap_model(self.model), CRKDDistillationModel):
            self.model = CRKDDistillationModel(
                teacher_model=self.teacher_model,
                student_model=self.model,
                lambda_feat=self.lambda_feat,
                lambda_proto=self.lambda_proto,
                lambda_score=self.lambda_score,
            )
            if hasattr(self, "freeze_layer_names") and "teacher_model." not in self.freeze_layer_names:
                self.freeze_layer_names.append("teacher_model.")
        super()._build_train_pipeline()
