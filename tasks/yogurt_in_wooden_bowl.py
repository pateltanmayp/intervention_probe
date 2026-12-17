"""YogurtInWoodenBowlTask: one object into one container; sibling of YogurtInBowlTask's object, into a bowl in the workdesk scene."""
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
    success = DoneTerm(func=object_in_container, params={"object": "yogurt_cup", "container": "wooden_bowl", "require_gripper_detached": True})


@dataclass
class YogurtInWoodenBowlTask(Task):
    contact_object_list = [
        "ceramic_mug", "glasses", "keyboard", "lizard_figurine", "marker",
        "remote_control", "rubiks_cube", "smartphone", "wooden_bowl",
        "spoon_big", "computer_mouse", "yogurt_cup", "oatmeal_raisin_cookies",
        "granola_bars", "table"
    ]
    scene = import_scene("workdesk.usda", contact_object_list)
    terminations = Terminations
    instruction = {
        "default": "Put the small red yogurt in the wooden bowl",
        "specific": "Pick up the small red yogurt container and place it inside the wooden bowl",
    }
    episode_length_s: int = 40
    subtasks = [pick_and_place(object=["yogurt_cup"], container="wooden_bowl", logical="all", score=1.0)]
