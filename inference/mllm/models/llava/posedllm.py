import os
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import MSELoss
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.generation.utils import GenerateOutput
from transformers.modeling_outputs import CausalLMOutputWithPast

from mllm.models.constants.llava_constants import IMAGE_TOKEN_INDEX, POSE_TOKEN_INDEX, IGNORE_INDEX
from mllm.utils.mm_utils import get_anyres_image_grid_shape, unpad_image
from mllm.utils.smpl_utils import rot6d_to_rotmat, batch_rodrigues, rotation_matrix_to_angle_axis

from .language_model.configuration_llada import LLaDAConfig
from .language_model.modeling_llada import LLaDAModel, LLaDAModelLM
from .multimodal_encoder.builder import build_vision_tower, build_pose_tower
from .multimodal_projector.builder import build_vision_projector, build_pose_projector


class PoseDLMConfig(LLaDAConfig):
    model_type = "posedllm"
    temperature: float = 0.0
    max_new_tokens: int = 1024
    do_sample: bool = False
    top_p: Optional[float] = None


class PoseDLMModel(LLaDAModel):
    config_class = PoseDLMConfig

    def __init__(self, config: PoseDLMConfig):
        super().__init__(config)
        if hasattr(config, "mm_vision_tower"):
            delay_load = getattr(config, "delay_load", False)
            self.vision_tower = build_vision_tower(config, delay_load=delay_load)
            self.mm_projector = build_vision_projector(config)

        self.pose_tower = build_pose_tower(config)
        self.pose_projector = build_pose_projector(config)

    def get_vision_tower(self):
        return getattr(self, "vision_tower", None)

    def get_pose_tower(self):
        return getattr(self, "pose_tower", None)


class PoseDLMForCausalLM(LLaDAModelLM):
    config_class = PoseDLMConfig
    supports_report_metrics: bool = True

    def __init__(self, config):
        LLaDAModelLM.__init__(self, config)
        config.model_type = "posedllm"

        self.model = PoseDLMModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.specical_pose_token_idx = 32000
        self.img_token_idx = IMAGE_TOKEN_INDEX
        self.pose_token_idx = POSE_TOKEN_INDEX

        self.alpha = float(os.getenv("POSE_LOSS_ALPHA", "10"))
        self.pose_root_weight = float(os.getenv("POSE_ROOT_WEIGHT", "1.0"))
        self.pose_body_weight = float(os.getenv("POSE_BODY_WEIGHT", "1.0"))
        self.pose_joint_weight = float(os.getenv("POSE_JOINT_WEIGHT", "0.0"))
        self.pose_joint_use_pa = os.getenv("POSE_JOINT_USE_PA", "0").lower() in {"1", "true", "yes"}
        self.pose_joint_loss_type = os.getenv("POSE_JOINT_LOSS_TYPE", "l2").lower()
        self._smpl_loss_model = None
        self.pose_decoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.Linear(config.hidden_size, 144),
        )
        self.post_init()

    def get_model(self):
        return self.model

    def get_vision_tower(self):
        return self.model.get_vision_tower()

    def get_pose_tower(self):
        return self.model.get_pose_tower()

    def set_img_token_idx(self, new_token_id):
        print("Setting the image token id:", new_token_id)
        self.img_token_idx = new_token_id

    def set_image_token_id(self, new_token_id):
        self.set_img_token_idx(new_token_id)

    def set_pose_token_id(self, new_token_id):
        print("Setting the pose token id:", new_token_id)
        self.specical_pose_token_idx = new_token_id

    def get_img_token_id(self):
        return self.img_token_idx

    def get_image_token_id(self):
        return self.get_img_token_id()

    def get_pose_token_id(self):
        return self.pose_token_idx

    def _get_smpl_loss_model(self, device):
        if self.pose_joint_weight <= 0:
            return None
        if self._smpl_loss_model is None:
            from evaluation.smpl.smpl_official import SMPL as EvalSMPL

            smpl_model_path = os.getenv("POSE_SMPL_MODEL_PATH", "evaluation/smpl/additional/SMPL_NEUTRAL.pkl")
            self._smpl_loss_model = EvalSMPL(smpl_model_path, batch_size=1, create_transl=False)
        self._smpl_loss_model = self._smpl_loss_model.to(device=device)
        return self._smpl_loss_model

    def _compute_joint_loss(self, pose_pred_rotmat, pose_target):
        smpl = self._get_smpl_loss_model(pose_pred_rotmat.device)
        if smpl is None:
            return None

        pose_batch_size = pose_pred_rotmat.shape[0]
        pred_aa = rotation_matrix_to_angle_axis(
            pose_pred_rotmat.reshape(-1, 3, 3).float()
        ).reshape(pose_batch_size, 24, 3)
        gt_aa = pose_target.float().reshape(pose_batch_size, 24, 3)
        betas = torch.zeros((pose_batch_size, 10), dtype=pred_aa.dtype, device=pred_aa.device)

        pred_joints = smpl(
            body_pose=pred_aa[:, 1:],
            global_orient=pred_aa[:, :1],
            betas=betas,
            pose2rot=True,
        )[:, :24]
        gt_joints = smpl(
            body_pose=gt_aa[:, 1:],
            global_orient=gt_aa[:, :1],
            betas=betas,
            pose2rot=True,
        )[:, :24]

        pred_joints = pred_joints - pred_joints[:, :1]
        gt_joints = gt_joints - gt_joints[:, :1]

        if self.pose_joint_use_pa:
            pred_center = pred_joints.mean(dim=1, keepdim=True)
            gt_center = gt_joints.mean(dim=1, keepdim=True)
            pred_joints = pred_joints - pred_center
            gt_joints = gt_joints - gt_center

        if self.pose_joint_loss_type == "l1":
            return torch.nn.functional.l1_loss(pred_joints, gt_joints)
        return torch.nn.functional.mse_loss(pred_joints, gt_joints)

    def encode_images(self, images):
        image_features = self.get_vision_tower()(images)
        image_features = self.model.mm_projector(image_features)
        return image_features

    def encode_poses(self, smpl_poses):
        pose_features = self.get_pose_tower()(smpl_poses)
        pose_features = self.model.pose_projector(pose_features)
        return pose_features

    def _extract_stop_strings(self, stopping_criteria):
        if stopping_criteria is None:
            return None
        stop_strings = []
        for item in stopping_criteria:
            if isinstance(item, str) and item:
                stop_strings.append(item)
            elif hasattr(item, "keywords"):
                stop_strings.extend([kw for kw in item.keywords if kw])
        return stop_strings or None

    def _decode_pose_from_hidden_states(self, hidden_states, pose_token_mask, gt_smpl_values=None):
        pose_token_counts = pose_token_mask.int().sum()
        if pose_token_counts.item() <= 0:
            return None, None

        pose_hidden_states = hidden_states[pose_token_mask]
        pose_pred = self.pose_decoder(pose_hidden_states)

        pose_targets = None
        if gt_smpl_values is not None:
            batch_pose_token_counts = pose_token_mask.int().sum(-1)
            pose_token_offset = batch_pose_token_counts.cumsum(-1)
            pose_token_offset = torch.cat([
                torch.zeros(1, dtype=torch.long, device=pose_token_offset.device),
                pose_token_offset,
            ], dim=0)
            pose_target_list = []
            pose_pred_list = []
            batch_size = batch_pose_token_counts.shape[0]
            for i in range(batch_size):
                start_i, end_i = pose_token_offset[i], pose_token_offset[i + 1]
                pose_target_list.append(gt_smpl_values[start_i:end_i])
                pose_pred_list.append(pose_pred[start_i:end_i])
            pose_targets = torch.cat(pose_target_list, dim=0).to(pose_pred.device)
            pose_pred = torch.cat(pose_pred_list, dim=0).to(pose_pred.device)
        return pose_pred, pose_targets

    def _build_pose_token_mask(self, labels: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if labels is None:
            return None
        batch_size = labels.shape[0]
        pose_token_mask = labels[:, 1:] == self.specical_pose_token_idx
        pose_token_mask = torch.cat(
            [
                pose_token_mask,
                torch.zeros((batch_size, 1), dtype=torch.bool, device=labels.device),
            ],
            dim=1,
        )
        return pose_token_mask

    def _build_pose_token_mask_for_inference(self, labels: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if labels is None:
            return None
        return labels == self.specical_pose_token_idx

    def _compute_pose_loss(self, hidden_states, labels, gt_smpl_values):
        if labels is None or gt_smpl_values is None:
            return None
        pose_token_mask = self._build_pose_token_mask(labels)
        pose_pred, pose_target = self._decode_pose_from_hidden_states(hidden_states, pose_token_mask, gt_smpl_values)
        if pose_pred is None or pose_target is None:
            return None
        pose_batch_size = pose_pred.shape[0]
        pose_pred_rotmat = rot6d_to_rotmat(pose_pred.reshape(-1, 24, 6).float()).reshape(pose_batch_size, 24, 3, 3).type_as(pose_pred)
        gt_rotmat = batch_rodrigues(pose_target.float().view(-1, 3)).reshape(-1, 24, 3, 3).type_as(pose_pred)
        loss_smpl = MSELoss(reduction="mean")
        root_loss = loss_smpl(pose_pred_rotmat[:, :1], gt_rotmat[:, :1])
        body_loss = loss_smpl(pose_pred_rotmat[:, 1:], gt_rotmat[:, 1:])
        pose_loss = self.pose_root_weight * root_loss + self.pose_body_weight * body_loss
        joint_loss = self._compute_joint_loss(pose_pred_rotmat, pose_target)
        if joint_loss is not None:
            pose_loss = pose_loss + self.pose_joint_weight * joint_loss
        return pose_loss

    def _should_apply_pose_supervision(
        self,
        labels: Optional[torch.Tensor],
        gt_smpl_values: Optional[torch.Tensor],
    ) -> bool:
        if labels is None or gt_smpl_values is None:
            return False
        if gt_smpl_values.numel() == 0:
            return False
        if self.alpha == 0:
            return False
        return bool((labels == self.specical_pose_token_idx).any().item())

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        input_smpl_values: Optional[torch.FloatTensor] = None,
        gt_smpl_values: Optional[torch.FloatTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        apply_pose_supervision = self._should_apply_pose_supervision(labels, gt_smpl_values)
        need_hidden_states = bool(output_hidden_states) or apply_pose_supervision
        use_cache = False if use_cache is None else use_cache

        if inputs_embeds is None:
            (
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                inputs_embeds,
                labels,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                past_key_values,
                labels,
                pixel_values,
                input_smpl_values,
                image_sizes,
            )

        if labels is None:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=need_hidden_states,
                return_dict=True,
                cache_position=cache_position,
            )
            hidden_states = outputs.last_hidden_state
            logits = self.lm_head(hidden_states).float()
            loss = None
        else:
            outputs = super().forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=False,
                output_attentions=output_attentions,
                output_hidden_states=need_hidden_states,
                return_dict=True,
                cache_position=cache_position,
            )
            hidden_states = outputs.hidden_states[-1] if outputs.hidden_states is not None else None
            logits = outputs.logits
            loss = outputs.loss
            pose_loss = self._compute_pose_loss(hidden_states, labels, gt_smpl_values) if apply_pose_supervision else None
            if pose_loss is not None:
                loss = loss + self.alpha * pose_loss
                if hasattr(self, "report_metrics") and callable(self.report_metrics):
                    self.report_metrics(poseloss=self.alpha * pose_loss)

        if not return_dict:
            output = (logits, None, outputs.hidden_states if need_hidden_states else None, outputs.attentions)
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=getattr(outputs, "past_key_values", None),
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions,
        )

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids,
        position_ids,
        attention_mask,
        past_key_values,
        labels,
        images,
        smpl_pose_params,
        image_sizes=None,
    ):
        img_token_idx = self.get_img_token_id()
        pose_token_idx = self.get_pose_token_id()

        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or (input_ids.shape[1] == 1 and past_key_values is not None):
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if type(images) is list or images.ndim == 5:
            if type(images) is list:
                images = [x.unsqueeze(0) if x.ndim == 3 else x for x in images]
            concat_images = torch.cat([image for image in images], dim=0)
            image_features = self.encode_images(concat_images)
            split_sizes = [image.shape[0] for image in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            mm_patch_merge_type = getattr(self.config, "mm_patch_merge_type", "flat")
            image_aspect_ratio = getattr(self.config, "image_aspect_ratio", "square")
            if mm_patch_merge_type == "flat":
                image_features = [x.flatten(0, 1) for x in image_features]
            elif mm_patch_merge_type.startswith("spatial"):
                new_image_features = []
                for image_idx, image_feature in enumerate(image_features):
                    if image_feature.shape[0] > 1:
                        base_image_feature = image_feature[0]
                        image_feature = image_feature[1:]
                        height = width = self.get_vision_tower().num_patches_per_side
                        assert height * width == base_image_feature.shape[0]
                        if image_aspect_ratio == "anyres":
                            num_patch_width, num_patch_height = get_anyres_image_grid_shape(
                                image_sizes[image_idx],
                                self.config.image_grid_pinpoints,
                                self.get_vision_tower().config.image_size,
                            )
                            image_feature = image_feature.view(num_patch_height, num_patch_width, height, width, -1)
                        else:
                            raise NotImplementedError
                        if "unpad" in mm_patch_merge_type:
                            image_feature = image_feature.permute(4, 0, 2, 1, 3).contiguous()
                            image_feature = image_feature.flatten(1, 2).flatten(2, 3)
                            image_feature = unpad_image(image_feature, image_sizes[image_idx])
                            image_feature = torch.cat(
                                (
                                    image_feature,
                                    self.model.image_newline[:, None, None].expand(*image_feature.shape[:-1], 1).to(image_feature.device),
                                ),
                                dim=-1,
                            )
                            image_feature = image_feature.flatten(1, 2).transpose(0, 1)
                        else:
                            image_feature = image_feature.permute(0, 2, 1, 3, 4).contiguous()
                            image_feature = image_feature.flatten(0, 3)
                        image_feature = torch.cat((base_image_feature, image_feature), dim=0)
                    else:
                        image_feature = image_feature[0]
                        if "unpad" in mm_patch_merge_type:
                            image_feature = torch.cat((image_feature, self.model.image_newline[None].to(image_feature.device)), dim=0)
                    new_image_features.append(image_feature)
                image_features = new_image_features
            else:
                raise ValueError(f"Unexpected mm_patch_merge_type: {self.config.mm_patch_merge_type}")
        else:
            image_features = self.encode_images(images)

        pose_encoder = self.get_pose_tower()
        pose_features = self.encode_poses(smpl_pose_params) if pose_encoder is not None else None

        if getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(self.config, "mm_use_im_start_end", False):
            raise NotImplementedError

        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if position_ids is None:
            position_ids = torch.arange(0, input_ids.shape[1], dtype=torch.long, device=input_ids.device)
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        input_ids = [cur_input_ids[cur_attention_mask] for cur_input_ids, cur_attention_mask in zip(input_ids, attention_mask)]
        labels = [cur_labels[cur_attention_mask] for cur_labels, cur_attention_mask in zip(labels, attention_mask)]

        new_input_embeds = []
        new_labels = []
        cur_image_idx = 0
        cur_pose_idx = 0

        for batch_idx, cur_input_ids in enumerate(input_ids):
            aux_token_indices = torch.where((cur_input_ids == img_token_idx) | (cur_input_ids == pose_token_idx))[0].tolist()
            num_multi_data = len(aux_token_indices)

            pose_token_indices = torch.where(cur_input_ids == pose_token_idx)[0].tolist()
            pose_modality_flag = [1 if item in pose_token_indices else 0 for item in aux_token_indices]
            num_poses = len(pose_token_indices)
            num_images = num_multi_data - num_poses

            if num_multi_data == 0:
                cur_image_features = image_features[cur_image_idx]
                cur_pose_features = pose_features[cur_pose_idx]
                cur_input_embeds_1 = self.get_model().embed_tokens(cur_input_ids)
                cur_input_embeds = torch.cat([cur_input_embeds_1, cur_image_features[0:0], cur_pose_features[0:0]], dim=0)
                new_input_embeds.append(cur_input_embeds)
                new_labels.append(labels[batch_idx])
                cur_image_idx += 1
                cur_pose_idx += 1
                continue

            special_token_indices = [-1] + aux_token_indices + [cur_input_ids.shape[0]]
            cur_input_ids_noim = []
            cur_labels = labels[batch_idx]
            cur_labels_noim = []
            for i in range(len(special_token_indices) - 1):
                cur_input_ids_noim.append(cur_input_ids[special_token_indices[i] + 1:special_token_indices[i + 1]])
                cur_labels_noim.append(cur_labels[special_token_indices[i] + 1:special_token_indices[i + 1]])
            split_sizes = [x.shape[0] for x in cur_labels_noim]

            cur_input_embeds = self.get_model().embed_tokens(torch.cat(cur_input_ids_noim))
            cur_input_embeds_no_im = torch.split(cur_input_embeds, split_sizes, dim=0)
            cur_new_input_embeds = []
            cur_new_labels = []

            for i in range(num_multi_data + 1):
                cur_new_input_embeds.append(cur_input_embeds_no_im[i])
                cur_new_labels.append(cur_labels_noim[i])
                if i < num_multi_data:
                    if pose_modality_flag[i] == 1:
                        cur_features = pose_features[cur_pose_idx]
                        cur_pose_idx += 1
                    else:
                        cur_features = image_features[cur_image_idx]
                        cur_image_idx += 1
                    cur_new_input_embeds.append(cur_features)
                    cur_new_labels.append(torch.full((cur_features.shape[0],), IGNORE_INDEX, device=cur_labels.device, dtype=cur_labels.dtype))

            if num_images != 0 and num_poses == 0:
                cur_features = pose_features[cur_pose_idx]
                cur_pose_idx += 1
                cur_new_input_embeds.append(cur_features[0:0])
            elif num_poses != 0 and num_images == 0:
                cur_features = image_features[cur_image_idx]
                cur_image_idx += 1
                cur_new_input_embeds.append(cur_features[0:0])

            cur_new_input_embeds = [x.to(self.device) for x in cur_new_input_embeds]
            cur_new_input_embeds = torch.cat(cur_new_input_embeds)
            cur_new_labels = torch.cat(cur_new_labels)

            new_input_embeds.append(cur_new_input_embeds)
            new_labels.append(cur_new_labels)

        assert cur_image_idx == image_features.shape[0]
        assert cur_pose_idx == pose_features.shape[0]

        tokenizer_model_max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if tokenizer_model_max_length is not None:
            new_input_embeds = [x[:tokenizer_model_max_length] for x in new_input_embeds]
            new_labels = [x[:tokenizer_model_max_length] for x in new_labels]

        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)

        new_input_embeds_padded = []
        new_labels_padded = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=attention_mask.dtype, device=attention_mask.device)
        position_ids = torch.zeros((batch_size, max_len), dtype=position_ids.dtype, device=position_ids.device)

        for i, (cur_new_embed, cur_new_labels) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_new_embed.shape[0]
            if getattr(self.config, "tokenizer_padding_side", "right") == "left":
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                            cur_new_embed,
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, -cur_len:] = cur_new_labels
                    attention_mask[i, -cur_len:] = True
                    position_ids[i, -cur_len:] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)
            else:
                new_input_embeds_padded.append(
                    torch.cat(
                        (
                            cur_new_embed,
                            torch.zeros((max_len - cur_len, cur_new_embed.shape[1]), dtype=cur_new_embed.dtype, device=cur_new_embed.device),
                        ),
                        dim=0,
                    )
                )
                if cur_len > 0:
                    new_labels_padded[i, :cur_len] = cur_new_labels
                    attention_mask[i, :cur_len] = True
                    position_ids[i, :cur_len] = torch.arange(0, cur_len, dtype=position_ids.dtype, device=position_ids.device)

        new_input_embeds = torch.stack(new_input_embeds_padded, dim=0)

        if _labels is None:
            new_labels = None
        else:
            new_labels = new_labels_padded

        if _attention_mask is None:
            attention_mask = None
        else:
            attention_mask = attention_mask.to(dtype=_attention_mask.dtype)

        if _position_ids is None:
            position_ids = None

        return None, position_ids, attention_mask, past_key_values, new_input_embeds, new_labels

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        input_smpl_values = kwargs.pop("input_smpl_values", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if images is not None:
            inputs["images"] = images
        if input_smpl_values is not None:
            inputs["input_smpl_values"] = input_smpl_values
        if image_sizes is not None:
            inputs["image_sizes"] = image_sizes
        return inputs

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        input_smpl_values: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        if input_ids is None:
            raise ValueError("input_ids is required for posedllm generation")
        if input_ids.size(0) != 1:
            raise ValueError("posedllm generation currently only supports batch size 1")

        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            raise NotImplementedError("`inputs_embeds` is not supported")

        if pixel_values is not None or input_smpl_values is not None:
            (
                _,
                position_ids,
                attention_mask,
                _,
                inputs_embeds,
                _,
            ) = self.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids,
                attention_mask,
                None,
                None,
                pixel_values,
                input_smpl_values,
                image_sizes=image_sizes,
            )
        else:
            inputs_embeds = self.get_model().embed_tokens(input_ids)

        if inputs_embeds is None:
            raise ValueError("Failed to build multimodal inputs for posedllm generation")

        streamer = kwargs.pop("streamer", None)
        if streamer is not None:
            warnings.warn("posedllm.generate ignores streamer and returns the final sequence after diffusion decoding.")

        tokenizer = kwargs.pop("tokenizer", None) or getattr(self, "_posedllm_tokenizer", None)
        stop_strings = kwargs.pop("stop_strings", None)
        if stop_strings is None and "stop_str" in kwargs and kwargs["stop_str"]:
            stop_strings = [kwargs["stop_str"]]
        stop_strings = stop_strings or self._extract_stop_strings(kwargs.pop("stopping_criteria", None))

        gen_length = kwargs.pop("gen_length", None)
        max_new_tokens = kwargs.pop("max_new_tokens", None)
        max_length = kwargs.pop("max_length", None)
        prompt_length = inputs_embeds.shape[1]
        if gen_length is None:
            if max_new_tokens is not None:
                gen_length = max_new_tokens
            elif max_length is not None:
                gen_length = max(1, max_length - prompt_length)
            else:
                gen_length = getattr(self.config, "max_new_tokens", 256)
        max_context = getattr(self.config, "max_position_embeddings", None)
        if max_context is not None:
            gen_length = max(1, min(gen_length, max_context - prompt_length))

        block_length = kwargs.pop("block_length", gen_length)
        steps = kwargs.pop("steps", 128)
        temperature = kwargs.pop("temperature", getattr(self.config, "temperature", 0.0))
        cfg_scale = kwargs.pop("cfg_scale", 0.0)
        remasking = kwargs.pop("remasking", "low_confidence")
        mask_id = kwargs.pop("mask_id", 126336)
        generation_suffix = kwargs.pop("generation_suffix", None)

        return super().generate_with_embeds(
            inputs_embeds=inputs_embeds,
            steps=steps,
            gen_length=gen_length,
            block_length=block_length,
            temperature=temperature,
            cfg_scale=cfg_scale,
            remasking=remasking,
            mask_id=mask_id,
            tokenizer=tokenizer,
            stopping_criteria=stop_strings,
            generation_suffix=generation_suffix,
            **kwargs,
        )

    @torch.no_grad()
    def chat(
        self,
        input_ids: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        input_smpl_values: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if input_ids is None or input_ids.size(0) != 1:
            raise ValueError("posedllm.chat currently only supports batch size 1")

        kwargs.update(
            return_dict_in_generate=True,
            output_hidden_states=True,
        )
        outputs = self.generate(
            input_ids=input_ids,
            pixel_values=pixel_values,
            input_smpl_values=input_smpl_values,
            image_sizes=image_sizes,
            **kwargs,
        )
        output_ids = outputs.sequences if hasattr(outputs, "sequences") else outputs
        output_hidden_states = getattr(outputs, "hidden_states", None)

        pose_token_searched = (output_ids[:, 1:] == self.specical_pose_token_idx).nonzero()
        if len(pose_token_searched) <= 0 or output_hidden_states is None:
            return output_ids, [None] * input_ids.size(0)

        beam_search = hasattr(outputs, "beam_indices")
        pose_token_num_batch = [0] * input_ids.size(0)
        pose_embedding = []
        for batch_id, pose_token_id in pose_token_searched:
            pose_token_num_batch[batch_id] += 1
            if beam_search:
                beam_idx = outputs.beam_indices[batch_id, pose_token_id]
                pose_loc_feat = output_hidden_states[pose_token_id][beam_idx]
            else:
                pose_loc_feat = output_hidden_states[pose_token_id]
            pose_embedding.append(pose_loc_feat.squeeze(1))

        pose_embedding = torch.cat(pose_embedding, dim=0)
        pose_pred = self.pose_decoder(pose_embedding)
        batch_size = pose_pred.shape[0]
        pose_pred_rotmat = rot6d_to_rotmat(pose_pred.float()).reshape(batch_size * 24, 3, 3)
        pose_pred_aa = rotation_matrix_to_angle_axis(pose_pred_rotmat).contiguous().reshape(batch_size, 72)
        pose_pred_result = torch.split_with_sizes(pose_pred_aa, pose_token_num_batch)
        return output_ids, list(pose_pred_result)


try:
    AutoConfig.register("posedllm", PoseDLMConfig)
except ValueError:
    pass

try:
    AutoModelForCausalLM.register(PoseDLMConfig, PoseDLMForCausalLM)
except ValueError:
    pass
