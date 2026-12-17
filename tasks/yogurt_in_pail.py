"""YogurtInPailTask: one object into one container; sibling of YogurtInBowlTask's object, into the grey bin of the workdesk_snacks scene."""
from dataclasses import dataclass

import isaaclab.envs.mdp as mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from robolab.core.scenes.utils import import_scene
from robolab.core.task.conditionals import object_in_container, pick_and_place
from robolab.core.task.task import Task


@configclass
class Terminations:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=object_in_container, params={"object": "yogurt_cup", "container": "plasticpail_a02", "require_gripper_detached": True})


@dataclass
class YogurtInPailTask(Task):
    contact_object_list = [
        "ceramic_mug", "glasses", "keyboard", "marker", "remote_control",
        "smartphone", "wooden_bowl", "spoon_big", "computer_mouse",
        "yogurt_cup", "pitcher", "plasticpail_a02", "apple_01", "table"
    ]
    scene = import_scene("workdesk_snacks.usda", contact_object_list)
    terminations = Terminations
    instruction = {
        "default": "Throw away the small red yogurt",
        "specific": "Pick up the small red yogurt container and drop it into the grey bin",
    }
    episode_length_s: int = 40
    subtasks = [pick_and_place(object=["yogurt_cup"], container="plasticpail_a02", logical="all", score=1.0)]
