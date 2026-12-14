"""Three-view AR5 delta command data for the unchanged GR00T N1.5 training entry.

Actions are base-frame target translation increments (metres), spatial target
rotation increments (axis-angle, radians), and the absolute sent jaw opening
(raw/255, 1=open). Images and task text are the observations. The original
recordings have no dense joint or measured gripper state over a whole task.
"""


class AR5LeftNativeConfig:
    video_keys = ["video.cam_left_wrist", "video.cam_right_wrist", "video.cam_high"]
    state_keys = []
    action_keys = ["action.left_flange_delta_xyz", "action.left_flange_delta_rotvec", "action.left_gripper"]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        from gr00t.data.dataset import ModalityConfig

        keys = {"video": self.video_keys, "action": self.action_keys, "language": self.language_keys}
        return {name: ModalityConfig(
            delta_indices=self.action_indices if name == "action" else self.observation_indices,
            modality_keys=fields) for name, fields in keys.items()}

    def transform(self):
        from gr00t.data.transform.base import ComposedModalityTransform
        from gr00t.data.transform.concat import ConcatTransform
        from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform
        from gr00t.data.transform.video import VideoResize, VideoToNumpy, VideoToTensor
        from gr00t.model.transforms import GR00TTransform

        transforms = []
        # Native video transforms combine all supplied keys before resizing. The
        # three original AR5 camera streams have two different image dimensions.
        for key in self.video_keys:
            transforms.append(VideoToTensor(apply_to=[key]))
            transforms.append(VideoResize(apply_to=[key], height=224, width=224, interpolation="linear"))
        transforms.append(VideoToNumpy(apply_to=self.video_keys))
        signals = self.action_keys
        transforms.extend([
            StateActionToTensor(apply_to=signals),
            StateActionTransform(apply_to=signals, normalization_modes={key: "min_max" for key in signals}),
            ConcatTransform(video_concat_order=self.video_keys, state_concat_order=None,
                            action_concat_order=self.action_keys),
            GR00TTransform(state_horizon=1, action_horizon=16, max_state_dim=64, max_action_dim=32),
        ])
        return ComposedModalityTransform(transforms=transforms)
